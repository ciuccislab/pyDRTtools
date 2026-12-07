; Inno Setup 6 script of the per-user Windows installer (no administrator rights needed).
; build.bat passes the version and the build folder:
;   ISCC /DMyAppVersion=2.4.6 /DBuildDir=<checkout>\build\windows pyDRTtools.iss
; Relative paths are relative to this file.

#ifndef MyAppVersion
  #error Pass the version: ISCC /DMyAppVersion=<version> pyDRTtools.iss
#endif
#ifndef BuildDir
  #define BuildDir "..\..\build\windows"
#endif
#define MyAppName "pyDRTtools"
#define MyAppExeName "pyDRTtools.exe"
#define MyAppPublisher "Ciuccislab"
#define MyAppURL "https://github.com/ciuccislab/pyDRTtools"
; GUI.WINDOWS_APP_USER_MODEL_ID: the shortcuts carry the ID the running window sets, so Windows groups and pins them as one.
#define MyAppUserModelID "Ciuccislab.pyDRTtools"

[Setup]
; The AppId of the 2.2.10 installer, so that a new version replaces an earlier installation.
AppId={{A19B726A-933A-4FD9-A119-8CB933763515}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}/issues
AppUpdatesURL={#MyAppURL}/releases
VersionInfoVersion={#MyAppVersion}
VersionInfoProductVersion={#MyAppVersion}
VersionInfoDescription={#MyAppName} {#MyAppVersion} installer
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\{#MyAppName}
DisableProgramGroupPage=yes
UsePreviousAppDir=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
LicenseFile=..\..\LICENSE
SetupIconFile=pyDRTtools.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName={#MyAppName} {#MyAppVersion}
OutputDir={#BuildDir}
OutputBaseFilename={#MyAppName}-{#MyAppVersion}-Windows-x64-Setup
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[InstallDelete]
; Libraries of an earlier version must not mix with the new ones (other NumPy, SciPy or Qt builds).
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "{#BuildDir}\dist\pyDRTtools\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; AppUserModelID: "{#MyAppUserModelID}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; AppUserModelID: "{#MyAppUserModelID}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#MyAppName}}"; Flags: nowait postinstall skipifsilent
