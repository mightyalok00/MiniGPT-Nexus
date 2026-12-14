[Setup]
AppName=MiniGPT Nexus
AppVersion=2.0.0
DefaultDirName={localappdata}\MiniGPT Nexus\2.0.0
PrivilegesRequired=lowest
ArchitecturesAllowed=x64
OutputDir=..\dist
OutputBaseFilename=MiniGPT-Nexus-Setup
WizardStyle=modern
LicenseFile=..\LICENSE
Compression=zip
DisableProgramGroupPage=yes
[Files]
Source: "..\dist\stage\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion
[Icons]
Name: "{userdesktop}\MiniGPT Nexus"; Filename: "{app}\desktop.bat"; WorkingDir: "{app}"
Name: "{userprograms}\MiniGPT Nexus"; Filename: "{app}\desktop.bat"; WorkingDir: "{app}"
[Run]
Filename: "{app}\desktop.bat"; WorkingDir: "{app}"; Description: "Download Python, CUDA dependencies and local models (several GB), then start Nexus"; Flags: postinstall shellexec skipifsilent nowait
