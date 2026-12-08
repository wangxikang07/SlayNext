package com.stsai;

import com.megacrit.cardcrawl.cards.AbstractCard;
import java.util.Collection;

/**
 * Thin facade coordinating autonomous combat, macro routing, and game-lifecycle updates.
 * Modularized delegates live in {@link CombatAgentDriver}, {@link MacroRouteDriver}, and {@link ModLifecycleBridge}.
 */
public class AIBattleController {

    private final ONNXInference model;
    private final MacroInference macroModel;
    private final MacroCriticInference macroCritic;
    private final CombatAgentDriver combatDriver;
    private final MacroRouteDriver macroDriver;
    private final ModLifecycleBridge lifecycleBridge;

    public AIBattleController(ONNXInference model) {
        this(model, false);
    }

    public AIBattleController(ONNXInference model, boolean skipLegacyMacro) {
        this.model = model;
        this.macroModel = skipLegacyMacro ? null : new MacroInference("/macro_model.onnx");
        this.macroCritic = skipLegacyMacro ? null : new MacroCriticInference("/macro_critic.onnx");
        this.combatDriver = new CombatAgentDriver();
        this.macroDriver = new MacroRouteDriver(this.macroCritic);
        this.lifecycleBridge = new ModLifecycleBridge();
    }

    public MacroCriticInference getMacroCritic() {
        return macroCritic;
    }

    public void setActive(boolean active) {
        lifecycleBridge.setActive(active);
    }

    public boolean isActive() {
        return lifecycleBridge.isActive();
    }

    public void onUpdate() {
        lifecycleBridge.onUpdate(combatDriver, macroDriver, model, macroModel);
    }

    /**
     * Policy Margin Gating & Prior Forwarding: forward neural policy prior to search engine (PUCT guidance)
     * DEFAULT IS ON since 2026-10-30; -Dstsai.search.prior=0 suppresses it. This default
     * has been flipped twice and both flips were measurements:
     *   2026-10-29 OFF on the strength of "18.67 floors with the prior vs 34.08 without".
     *     The prior-on arm was an INTERRUPTED 3-RUN BATCH, not 25 seeds: history entry
     *     [94] (tag ep9-41dbg) records n=3, floors 16/24/16, logged 9 minutes after its
     *     build. The 15-floor gap was that batch's noise, not the prior's fault.
     *   2026-10-30 ON, measured on the very jar the 34.68 baseline was set with
     *     (onnx 69749b010a81, ep12 weights), the two ep5b halves re-run with only this
     *     switch changed:
     *       prior off: 35.12 / 34.24 -> 34.68 floors (boss 94%, act2 40%, 3 wins/50)
     *       prior on : 37.16 / 36.08 -> 36.62 floors (boss 100%, act2 46%, 4 wins/50)
     *     Paired by seed: +1.53 +- 1.72 over 47 common seeds (t=0.89) -- better on every
     *     funnel metric, still inside one SE. The simulation with the same weights and 100
     *     seeds prefers prior-on by +6.04, so both ends now point the same way.
     * Mechanism: PUCT score is Q(a) + c_puct * P(a) * sqrt(N+1)/(1+n) and the action is the
     * VISIT argmax, so a peaked prior (top-1 mass 0.452 over 214 real decisions, 7.7 legal
     * actions) decides the first visits and 80 rollouts cannot undo it. The prior array is
     * EXACT (Java ONNX vs Python recompute: cosine 1.0000, max |dp| 0.0000), so this is a
     * bias, not an encoding bug: at 1600 sims prior-on recovers the prior-off action on
     * only 28% of the 67/214 disagreements, at 143 ms p50 -- more rollouts do not average
     * it away, a tempered prior would. Re-run both arms on new seeds before touching this.
     */
    public static boolean isSearchPriorEnabled() {
        boolean forwardPrior = "1".equals(System.getProperty("stsai.search.prior", "1"));
        return forwardPrior;
    }

    public static boolean isUnpurgeable(AbstractCard c) {
        return MacroRouteDriver.isUnpurgeable(c);
    }

    public static int getSmithPriority(AbstractCard c) {
        return MacroRouteDriver.getSmithPriority(c);
    }

    public static AbstractCard getBestSmithCard(Collection<AbstractCard> cards) {
        return MacroRouteDriver.getBestSmithCard(cards);
    }

    public static int getPurgePriority(AbstractCard c) {
        return MacroRouteDriver.getPurgePriority(c);
    }

    public static AbstractCard getBestPurgeCard(Collection<AbstractCard> cards) {
        return MacroRouteDriver.getBestPurgeCard(cards);
    }
}
