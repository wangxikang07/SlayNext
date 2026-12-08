import subprocess
import os

ps_cmd = 'Get-CimInstance Win32_Process -Filter "Name = \'python.exe\'" | Select-Object ProcessId, ParentProcessId, CommandLine | Format-List'
out = subprocess.check_output(['powershell', '-Command', ps_cmd]).decode('gbk', 'ignore')
print(out)
