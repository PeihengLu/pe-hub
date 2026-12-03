; PE Hub NSIS installer hooks for optional pedb / peen CLI installation.
; Installs thin .cmd shims into %LOCALAPPDATA%\pe-hub\bin and adds that folder
; to the current user's PATH without requiring administrator privileges.

!macro NSIS_HOOK_POSTINSTALL
  MessageBox MB_YESNO|MB_ICONQUESTION "Install pedb and peen CLI tools and add them to your user PATH?$\r$\n$\r$\n(You can also enable or disable this anytime from PE Hub Desktop Settings.)" IDNO skip_pe_hub_cli

  StrCpy $0 "$LOCALAPPDATA\pe-hub"
  CreateDirectory "$0\bin"

  ; Write pedb.cmd shim
  FileOpen $1 "$0\bin\pedb.cmd" w
  FileWrite $1 "@echo off$\r$\n"
  FileWrite $1 "setlocal$\r$\n"
  FileWrite $1 'set "PE_HUB_DATA=$0"$\r$\n'
  FileWrite $1 'set "PE_PROJECT_ROOT=%PE_HUB_DATA%"$\r$\n'
  FileWrite $1 'set "DATA_ROOT=%PE_HUB_DATA%\datasets"$\r$\n'
  FileWrite $1 'set "MODEL_ROOT=%PE_HUB_DATA%\vendor\models"$\r$\n'
  FileWrite $1 'set "WEIGHTS_ROOT=%PE_HUB_DATA%\weights"$\r$\n'
  FileWrite $1 'if not exist "%PE_HUB_DATA%\env\Scripts\pedb.exe" ($\r$\n'
  FileWrite $1 '  echo PE Hub Python environment is not set up yet. Launch the PE Hub desktop app first to finish setup.$\r$\n'
  FileWrite $1 '  exit /b 1$\r$\n'
  FileWrite $1 ')$\r$\n'
  FileWrite $1 '"%PE_HUB_DATA%\env\Scripts\pedb.exe" %*$\r$\n'
  FileClose $1

  ; Write peen.cmd shim
  FileOpen $1 "$0\bin\peen.cmd" w
  FileWrite $1 "@echo off$\r$\n"
  FileWrite $1 "setlocal$\r$\n"
  FileWrite $1 'set "PE_HUB_DATA=$0"$\r$\n'
  FileWrite $1 'set "PE_PROJECT_ROOT=%PE_HUB_DATA%"$\r$\n'
  FileWrite $1 'set "DATA_ROOT=%PE_HUB_DATA%\datasets"$\r$\n'
  FileWrite $1 'set "MODEL_ROOT=%PE_HUB_DATA%\vendor\models"$\r$\n'
  FileWrite $1 'set "WEIGHTS_ROOT=%PE_HUB_DATA%\weights"$\r$\n'
  FileWrite $1 'if not exist "%PE_HUB_DATA%\env\Scripts\peen.exe" ($\r$\n'
  FileWrite $1 '  echo PE Hub Python environment is not set up yet. Launch the PE Hub desktop app first to finish setup.$\r$\n'
  FileWrite $1 '  exit /b 1$\r$\n'
  FileWrite $1 ')$\r$\n'
  FileWrite $1 '"%PE_HUB_DATA%\env\Scripts\peen.exe" %*$\r$\n'
  FileClose $1

  ; Add %LOCALAPPDATA%\pe-hub\bin to HKCU Environment\Path via PowerShell (idempotent)
  nsExec::ExecToLog 'powershell -NoProfile -NonInteractive -WindowStyle Hidden -Command "$bin = Join-Path $env:LOCALAPPDATA ''pe-hub\bin''; $cur = [Environment]::GetEnvironmentVariable(''Path'', ''User''); $parts = @(); if ($cur) { $parts = $cur -split '';'' | Where-Object { $_ -ne '''' } }; if ($parts -notcontains $bin) { [Environment]::SetEnvironmentVariable(''Path'', (($parts + $bin) -join '';''), ''User'') }"'

  skip_pe_hub_cli:
!macroend

!macro NSIS_HOOK_POSTUNINSTALL
  ; Remove CLI shims and PATH entry on uninstall (keeps user datasets/weights intact).
  Delete "$LOCALAPPDATA\pe-hub\bin\pedb.cmd"
  Delete "$LOCALAPPDATA\pe-hub\bin\peen.cmd"
  nsExec::ExecToLog 'powershell -NoProfile -NonInteractive -WindowStyle Hidden -Command "$bin = Join-Path $env:LOCALAPPDATA ''pe-hub\bin''; $cur = [Environment]::GetEnvironmentVariable(''Path'', ''User''); if ($cur) { $parts = ($cur -split '';'') | Where-Object { $_ -ne '''' -and $_ -ne $bin }; [Environment]::SetEnvironmentVariable(''Path'', ($parts -join '';''), ''User'') }"'
!macroend
