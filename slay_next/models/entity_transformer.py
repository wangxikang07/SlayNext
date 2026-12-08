import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from slay_next.models.hl_gauss import HLGaussValueHead


class EntityTransformer(nn.Module):
    """
    SlayNext 3.0 Entity-Level Transformer Token Architecture with Scale-Invariant Cosine Pointer Network.
    
    Treats the state as a sequence of 25 Entity Tokens:
      - 1 Global Context Token (Player stats + Relics + Deck stats)
      - 20 Card Tokens (obs[96..256]: battle hand in slots 0..9, macro deck window
        in slots 0..19; slots 10..19 are masked out during battle)
      - 4 Monster Entity Tokens (Monster ID embedding + Multi-Hot Buff Pool + Physical stats)
      
    Features Deep Cross-Attention and a Calibrated Cosine Pointer Network for targeted card actions.
    """
    def __init__(
        self,
        obs_dim: int = 492,
        action_dim: int = 76,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 1024,
        dropout: float = 0.0,
        n_cards: int = 375,
        n_monsters: int = 68,
        n_buffs: int = 45,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.d_model = d_model
        self.has_epoch6_combat = obs_dim >= 492
        global_in_dim = 128 if self.has_epoch6_combat else 100
        monster_scalar_dim = 9 if self.has_epoch6_combat else 8

        # 1. Global Context Token MLP:
        #    Epoch 6 (obs_dim >= 492): obs[0..96] + obs[456..488] (4 defensive + 16 pile + 12 counters = 128)
        #    Legacy  (obs_dim == 460): obs[0..96] + obs[456..460] (100)
        self.global_mlp = nn.Sequential(
            nn.Linear(global_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

        # 2. Card Tokens (obs[96..256]: 20 cards x 8 floats; battle hand uses slots 0..9)
        self.card_emb = nn.Embedding(n_cards, d_model)
        self.card_scalar_mlp = nn.Sequential(
            nn.Linear(7, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.card_norm = nn.LayerNorm(d_model)

        # 3. Monster Entity Tokens (obs[256..456]: 4 monsters x 50 floats + optional abs HP obs[488..492])
        self.monster_emb = nn.Embedding(n_monsters, d_model)
        self.buff_emb = nn.Embedding(n_buffs, d_model)
        self.buff_norm = nn.LayerNorm(d_model)
        # Zero-init scalar magnitude residual preserves single-buff stack counts lost by LayerNorm
        self.buff_mag_mlp = nn.Sequential(
            nn.Linear(40, 64),
            nn.GELU(),
            nn.Linear(64, d_model),
        )
        nn.init.zeros_(self.buff_mag_mlp[-1].weight)
        nn.init.zeros_(self.buff_mag_mlp[-1].bias)
        self.monster_scalar_mlp = nn.Sequential(
            nn.Linear(monster_scalar_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.monster_norm = nn.LayerNorm(d_model)

        # 4. Deep Multi-Head Self-Attention Transformer Backbone (Pre-LN with Final LayerNorm)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.final_norm = nn.LayerNorm(d_model)

        # 5. Robust Cosine Pointer Network (Card x Monster Cross-Attention Dot Product for 40 targeted actions)
        self.pointer_proj_card = nn.Linear(d_model, d_model)
        self.pointer_proj_monster = nn.Linear(d_model, d_model)
        self.temperature = nn.Parameter(torch.tensor(10.0))

        # 6. Action Heads (Non-targeted cards, Potions, End Turn)
        self.nontarget_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        n_potion_actions = self.action_dim - 51
        self.potion_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Linear(128, n_potion_actions),
        )
        self.end_turn_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        # 7. Value Head (Critic) + Zero-Disruption HL-Gauss Distributional Value Residual
        self.value_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.value_hl_head = HLGaussValueHead(
            d_model, num_bins=51, v_min=-32.0, v_max=48.0, sigma_ratio=0.75, hidden_dim=64,
        )
        self.value_hl_scale = nn.Parameter(torch.tensor(0.0))

        # 8. Auxiliary Dynamics Prediction Heads (MuZero Self-Supervised World-Model representation)
        self.aux_hp_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.aux_dmg_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        # 9. Battle Win-Probability Head (AlphaStS-style dual value, Aug 2026):
        # sigmoid P(win current battle). Direct 0/1 supervision at battle end
        # gives defense/boss decisions a far sharper credit signal than the
        # long-horizon GAE return the main critic learns.
        self.vwin_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(self, obs: torch.Tensor, mask: torch.Tensor = None, return_aux: bool = False,
                return_vwin: bool = False, return_hl: bool = False, hl_detach: bool = False):
        """
        Forward pass.
        Args:
            obs: (B, 456) Continuous structured state vector
            mask: (B, 76) Legal action mask (Optional)
            return_aux: bool (If True, return predicted next-turn HP delta and incoming damage)
            return_vwin: bool (If True, additionally return battle win probability)
        Returns:
            logits: (B, 76) Raw unnormalized action scores
            value: (B, 1) Scalar state value prediction
            (Optional) pred_hp_delta: (B, 1)
            (Optional) pred_dmg: (B, 1)
            (Optional) vwin: (B, 1) battle win probability in [0, 1]
        """
        B = obs.shape[0]

        # --- 1. Global Context Token ---
        if self.has_epoch6_combat:
            global_raw = torch.cat([obs[:, 0:96], obs[:, 456:488]], dim=-1)
        else:
            global_raw = torch.cat([obs[:, 0:96], obs[:, 456:460]], dim=-1)
        e_global = self.global_mlp(global_raw).unsqueeze(1)  # (B, 1, d_model)

        # --- 2. Card Tokens (20 slots; battle hand occupies slots 0..9, slots 10..19
        # carry the macro deck window and are pad-masked in battle) ---
        hand_raw = obs[:, 96:256].view(B, 20, 8)
        card_id = (hand_raw[:, :, 0] * 367.0).round().long().clamp(0, 374)
        card_scalar = hand_raw[:, :, 1:8]  # (B, 20, 7)
        valid_card = hand_raw[:, :, 7] > 0.5  # (B, 20)

        e_card = self.card_emb(card_id) + self.card_scalar_mlp(card_scalar)
        e_card = self.card_norm(e_card)  # (B, 20, d_model)

        # --- 3. Monster Entity Tokens (4 slots) ---
        monster_raw = obs[:, 256:456].view(B, 4, 50)
        monster_id = (monster_raw[:, :, 0] * 64.0).round().long().clamp(0, 67)
        monster_alive = monster_raw[:, :, 1] > 0.5  # (B, 4)

        buff_weights = monster_raw[:, :, 2:42]  # (B, 4, 40)
        buff_emb_weights = self.buff_emb.weight[:40]  # (40, d_model)
        buff_pooled = torch.matmul(buff_weights, buff_emb_weights)  # (B, 4, d_model)
        buff_pooled = self.buff_norm(buff_pooled) + self.buff_mag_mlp(buff_weights)

        monster_scalar = monster_raw[:, :, 42:50]  # (B, 4, 8)
        if self.has_epoch6_combat:
            abs_hp = obs[:, 488:492].unsqueeze(-1)  # (B, 4, 1)
            monster_scalar = torch.cat([monster_scalar, abs_hp], dim=-1)  # (B, 4, 9)
        e_monster = self.monster_emb(monster_id) + buff_pooled + self.monster_scalar_mlp(monster_scalar)
        e_monster = self.monster_norm(e_monster)  # (B, 4, d_model)

        # --- 4. Sequence Construction & Padding Mask ---
        tokens = torch.cat([e_global, e_card, e_monster], dim=1)  # (B, 25, d_model)

        pad_global = torch.zeros((B, 1), dtype=torch.bool, device=obs.device)
        pad_card = ~valid_card  # (B, 20)
        pad_monster = ~monster_alive  # (B, 4)
        key_padding_mask = torch.cat([pad_global, pad_card, pad_monster], dim=1)  # (B, 25)

        # --- 5. Transformer Self-Attention Encoding with Final LayerNorm ---
        H = self.final_norm(self.transformer(tokens, src_key_padding_mask=key_padding_mask))  # (B, 25, d_model)

        h_global = H[:, 0, :]           # (B, d_model)
        h_cards = H[:, 1:21, :]         # (B, 20, d_model)
        h_monsters = H[:, 21:25, :]     # (B, 4, d_model)

        # --- 6. Policy Action Heads with Calibrated Cosine Pointer Network ---
        # Policy heads operate on hand slots 0..9 ONLY (battle semantics unchanged);
        # deck slots 10..19 inform the value head through attention but never drive
        # battle action logits.
        h_hand = h_cards[:, :10, :]     # (B, 10, d_model)
        # 6a. Targeted Card Actions (40 actions: 10 cards x 4 monsters)
        q = F.normalize(self.pointer_proj_card(h_hand), p=2, dim=-1)         # (B, 10, d_model)
        k = F.normalize(self.pointer_proj_monster(h_monsters), p=2, dim=-1)  # (B, 4, d_model)
        pointer_scores = torch.bmm(q, k.transpose(1, 2)) * self.temperature  # (B, 10, 4)
        pointer_logits = pointer_scores.view(B, 40)                          # (B, 40)

        # 6b. Non-Targeted Card Actions (10 actions: Card 0..9 self/all)
        nontarget_logits = self.nontarget_head(h_hand).squeeze(-1)           # (B, 10)

        # 6c. Potion Actions (up to 25 actions: 5 potion slots x 5 targets)
        potion_logits = self.potion_head(h_global)

        # 6d. End Turn (1 action: index 75)
        endturn_logit = self.end_turn_head(h_global)                         # (B, 1)

        # Concat into unified Action Logits (default: 76-dim)
        logits = torch.cat([pointer_logits, nontarget_logits, potion_logits, endturn_logit], dim=-1)

        # --- 7. Value Head (Critic) + Zero-Disruption HL-Gauss Distributional Residual ---
        v_scalar = self.value_head(h_global)                                 # (B, 1)
        hl_in = h_global.detach() if hl_detach else h_global
        v_hl, hl_logits = self.value_hl_head(hl_in)                          # (B,), (B, K)
        # Non-negative gate keeps t=0 parity (scale=0 -> 0.0, nonzero grad) and blocks negative extrapolation
        hl_gate = torch.clamp(torch.tanh(self.value_hl_scale), 0.0, 1.0)
        value = v_scalar + hl_gate * (v_hl.unsqueeze(-1) - v_scalar)

        # Default path returns exactly (logits, value) so deployed-ONNX tracing
        # and all existing call sites stay unchanged.
        if return_aux and return_vwin:
            pred_hp_delta = self.aux_hp_head(h_global)                       # (B, 1)
            pred_dmg = self.aux_dmg_head(h_global)                           # (B, 1)
            vwin = torch.sigmoid(self.vwin_head(h_global))                   # (B, 1)
            if return_hl:
                return logits, value, pred_hp_delta, pred_dmg, vwin, hl_logits
            return logits, value, pred_hp_delta, pred_dmg, vwin

        if return_aux:
            pred_hp_delta = self.aux_hp_head(h_global)                       # (B, 1)
            pred_dmg = self.aux_dmg_head(h_global)                           # (B, 1)
            if return_hl:
                return logits, value, pred_hp_delta, pred_dmg, hl_logits
            return logits, value, pred_hp_delta, pred_dmg

        if return_vwin:
            vwin = torch.sigmoid(self.vwin_head(h_global))                   # (B, 1)
            if return_hl:
                return logits, value, vwin, hl_logits
            return logits, value, vwin

        if return_hl:
            return logits, value, hl_logits
        return logits, value

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Auto-populate missing zero-disruption HL-Gauss / buff magnitude residual keys on legacy checkpoints."""
        if isinstance(state_dict, dict):
            cur = self.state_dict()
            missing_ext = [
                k for k in cur
                if (
                    k.startswith("value_hl_head.")
                    or k == "value_hl_scale"
                    or k.startswith("buff_mag_mlp.")
                )
                and k not in state_dict
            ]
            if missing_ext:
                adapted = dict(state_dict)
                ref = next((v for v in state_dict.values() if isinstance(v, torch.Tensor)), None)
                dev = ref.device if ref is not None else "cpu"
                dt = ref.dtype if ref is not None else torch.float32
                for k in missing_ext:
                    adapted[k] = cur[k].to(device=dev, dtype=dt).clone()
                state_dict = adapted
        return super().load_state_dict(state_dict, strict=strict, assign=assign)


def graft_battle_obs_weights(sd: dict, target_obs_dim: int = 492) -> dict:
    """Zero-drift weight adapter expanding 460-dim legacy EntityTransformer to Epoch 6 492-dim."""
    if not isinstance(sd, dict) or target_obs_dim < 492:
        return sd
    out = dict(sd)
    g_key = "global_mlp.0.weight"
    if g_key in out and out[g_key].shape[1] == 100:
        old_w = out[g_key]
        new_w = torch.zeros((old_w.shape[0], 128), dtype=old_w.dtype, device=old_w.device)
        new_w[:, :100] = old_w
        out[g_key] = new_w
    m_key = "monster_scalar_mlp.0.weight"
    if m_key in out and out[m_key].shape[1] == 8:
        old_m = out[m_key]
        new_m = torch.zeros((old_m.shape[0], 9), dtype=old_m.dtype, device=old_m.device)
        new_m[:, :8] = old_m
        out[m_key] = new_m
    return out
