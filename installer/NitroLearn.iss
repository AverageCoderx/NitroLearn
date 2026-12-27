; NitroLearn's setup wizard, NitroLearn-Setup.exe. The release workflow (.github/workflows/release.yml, job
; "setup") builds it on Windows with Inno Setup (free for any use; https://jrsoftware.org/isinfo.php):
;     python tools\setup_wizard.py
;     ISCC /DAppVersion=<the version in Cargo.toml> installer\NitroLearn.iss
; It carries NitroLearn's own files (installer\build\app) and uv. Everything else downloads while it
; installs, done by tools\install_steps.py through install.ps1, exactly as "Install NitroLearn.cmd" does for
; the zip: this script only asks the questions and shows the progress.

#ifndef AppVersion
  #error Give the version: ISCC /DAppVersion=<the version in Cargo.toml> NitroLearn.iss
#endif
; The optional parts, as tools\install_steps.py names them (PARTS): the Components page's names.
#define Parts "gpu,rlbot,start_menu,desktop,rust,dev,recordings"
; Setup's name for NitroLearn, the same in every version (EntryId below).
#define AppIdentity "{8C1E5A42-3B7D-4F2A-9E61-6D0B7C2F4A19}"

[Setup]
; AppIdentity plus, for a second NitroLearn in another folder, its folder's mark (EntryId below), so each has
; its own line in Windows' Apps list. An AppId made by code needs UsePreviousLanguage=no.
AppId={code:EntryId}
UsePreviousLanguage=no
AppName=NitroLearn
AppVersion={#AppVersion}
AppVerName=NitroLearn {#AppVersion}
AppPublisher=Raze
AppPublisherURL=https://nitrolearn.net
AppSupportURL=https://discord.gg/MNGn6vKPMC
AppUpdatesURL=https://github.com/AverageCoderx/NitroLearn/releases
; One folder per user, no administrator rights; nothing outside it but the chosen shortcuts.
DefaultDirName={localappdata}\Programs\NitroLearn
PrivilegesRequired=lowest
DisableProgramGroupPage=yes
DisableWelcomePage=no
; Always shown, filled in with the last install's folder, so an upgrade says which folder it updates and a
; person with more than one install can pick the one to update.
DisableDirPage=no
; The folder is checked by the script (NextButtonClick): one question at most, and none for a folder an
; uninstall left with the user's bots in it.
DirExistsWarning=no
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
WizardStyle=modern
WizardImageFile=wizard-100.png,wizard-125.png,wizard-150.png,wizard-200.png,wizard-250.png
WizardSmallImageFile=wizard-small-100.png,wizard-small-125.png,wizard-small-150.png,wizard-small-200.png,wizard-small-250.png
WizardImageStretch=no
WizardImageBackColor=$0D0A08
SetupIconFile=..\python\nitro\brand\icon.ico
LicenseFile=build\license.rtf
OutputDir=build\output
OutputBaseFilename=NitroLearn-Setup
Compression=lzma2/max
SolidCompression=yes
UninstallDisplayName={code:EntryName}
UninstallDisplayIcon={app}\python\nitro\brand\icon.ico
; The uninstall entry in Windows' Apps list (one per-user key under HKCU, removed by uninstalling). Set it to
; "no" for an install that writes nothing to the registry: uninstall is then unins000.exe in the folder.
CreateUninstallRegKey=yes
; With PrivilegesRequired=lowest Inno Setup passes its RedirectionGuard mitigation on to the programs it runs
; (uv, cargo, the RLBot installer); a per-user install gains nothing from it, so it is off.
RedirectionGuard=no
; Unsigned for now: Windows SmartScreen shows "More info > Run anyway". With a code-signing certificate,
; name a sign tool when compiling (ISCC "/Snitrosign=signtool sign /fd sha256 /tr <timestamp url> /td sha256 $f")
; and uncomment these two lines:
;SignTool=nitrosign
;SignedUninstaller=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Messages]
WelcomeLabel2=This will install [name/ver] on your computer: train your own Rocket League bots, watch them play in 3D, and play them in RLBot.%n%nEverything goes into one folder that is yours. Your other programs and any Python you already have are not touched.%n%nSetup downloads about 3.5 GB, mostly PyTorch for your graphics card, and needs about 10 GB of free disk space with the recommended parts (about 2 GB without the graphics-card PyTorch). It takes about 20 minutes on a normal connection.
SelectDirLabel3=Setup will install [name] into the following folder. Your bots and settings are kept inside it too.
DiskSpaceGBLabel=NitroLearn needs about 10 GB of free disk space with the recommended parts (about 2 GB without the graphics-card PyTorch). A drive with lots of space (like D:) is a good choice if C: is nearly full.
DiskSpaceMBLabel=NitroLearn needs about 10 GB of free disk space with the recommended parts (about 2 GB without the graphics-card PyTorch). A drive with lots of space (like D:) is a good choice if C: is nearly full.
; Asked before the question about keeping the bots (the uninstall code), so it promises no full removal.
ConfirmUninstall=Uninstall %1?%n%nNext, you choose whether to keep your bots and settings. RLBot is a separate program and is not touched.
; Kept bots are named in their own message after this one (usDone), only when they were kept.
UninstalledAll=%1 is uninstalled.
SelectComponentsDesc=Which parts of NitroLearn should be installed?
; The last page says how to open it itself (HowToOpen).
FinishedLabelNoIcons=NitroLearn is installed.%n%nThe first time it opens, a short welcome walks you through making your first bot.%n%nTo uninstall, use Windows' Settings > Apps. It asks whether to keep your bots first.
FinishedLabel=NitroLearn is installed.%n%nThe first time it opens, a short welcome walks you through making your first bot.%n%nTo uninstall, use Windows' Settings > Apps. It asks whether to keep your bots first.

[Types]
Name: "recommended"; Description: "Recommended installation"
Name: "custom"; Description: "Custom installation"; Flags: iscustom

; The installer's menu (tools\install_steps.py), with the same parts and defaults. Sizes are on disk in the
; folder, the downloads kept in .cache included: "main" holds everything always installed, with PyTorch for
; the processor (about 2 GB); "gpu" what PyTorch for the graphics card adds (about 9 GB in place of 1.5), so
; the recommended parts come to about 9.6 GB. RLBot installs itself outside the folder.
[Components]
Name: "main"; Description: "NitroLearn, its own Python and the arena files"; Types: recommended custom; Flags: fixed; ExtraDiskSpaceRequired: 2147483648
Name: "gpu"; Description: "PyTorch for the graphics card (off: the slower processor version)"; Types: recommended; ExtraDiskSpaceRequired: 8053063680
Name: "rlbot"; Description: "RLBot v5, to play your bots in Rocket League (its own installer opens)"; Types: recommended
Name: "start_menu"; Description: "Start menu shortcut"; Types: recommended
Name: "desktop"; Description: "Desktop shortcut"
Name: "rust"; Description: "Tools to build your own Rust rewards"; ExtraDiskSpaceRequired: 1610612736
Name: "dev"; Description: "Developer tools (tests, rustfmt, clippy)"; ExtraDiskSpaceRequired: 1717986918
Name: "recordings"; Description: "RocketSim's game recordings now (else downloaded the first time a feature needs them)"; ExtraDiskSpaceRequired: 124780544

; The note an uninstall leaves beside the bots it kept goes once NitroLearn is in the folder again.
[InstallDelete]
Type: files; Name: "{app}\Kept by NitroLearn.txt"

[Files]
Source: "build\app\*"; DestDir: "{app}"; Components: main; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "build\uv\*"; DestDir: "{app}\.tools\uv"; Components: main; Flags: ignoreversion

[Run]
; Windowless, as the Start menu shortcut starts it (tools\app_shortcuts.ps1).
Filename: "{app}\.venv\Scripts\pythonw.exe"; Parameters: "-m nitro.dashboard.winapp open"; WorkingDir: "{app}"; Description: "Launch NitroLearn"; Flags: postinstall nowait skipifsilent; Check: InstallSucceeded

[UninstallRun]
Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\tools\app_shortcuts.ps1"" -Remove"; WorkingDir: "{app}"; Flags: runhidden waituntilterminated; RunOnceId: "RemoveShortcuts"

; What the install made in the folder, and NitroLearn's own folders (an update can add files to them). The
; user's own folders (UserFolders below) go only when the uninstaller is told not to keep them. The files at
; the top of the folder and .tmp are removed by the code below (RemoveTopFiles, RemoveTemporary): the user's
; packed bots and replays there, and an update's copies of the files they changed, stay when kept.
[UninstallDelete]
Type: filesandordirs; Name: "{app}\.venv"
Type: filesandordirs; Name: "{app}\.tools"
Type: filesandordirs; Name: "{app}\.cache"
Type: filesandordirs; Name: "{app}\collision_meshes"
Type: filesandordirs; Name: "{app}\rocketsim_recordings"
Type: filesandordirs; Name: "{app}\target"
Type: filesandordirs; Name: "{app}\build"
Type: filesandordirs; Name: "{app}\release-files"
Type: filesandordirs; Name: "{app}\.github"
Type: filesandordirs; Name: "{app}\LICENSES"
Type: filesandordirs; Name: "{app}\Shortcuts"
Type: filesandordirs; Name: "{app}\benchmarks"
Type: filesandordirs; Name: "{app}\configs"
Type: filesandordirs; Name: "{app}\crates"
Type: filesandordirs; Name: "{app}\docs"
Type: filesandordirs; Name: "{app}\installer"
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\site"
Type: filesandordirs; Name: "{app}\tests"
Type: filesandordirs; Name: "{app}\tools"

[Code]
const
  UserFolders = 'runs,my-settings,packs,replays,bots,ab,wandb,saves';
  { The user's own files at the top of the folder, by their endings: packed bots (nitro pack writes them
    in the folder it runs in) and replays. Kept with the user's folders. }
  UserFileEnds = '.nitropack.zip,.replay,.rlpr,.rlpr.zst';
  { In .tmp: the copies an update made of NitroLearn's files the user had changed (python\nitro\update.py). }
  UpdateBackups = '.tmp\update\replaced';
  { Written by an uninstall that keeps the user's folders, beside them. }
  KeptNote = 'Kept by NitroLearn.txt';
  DirectoryAttribute = $10;
  { RLBot v5's programs and their folder under %LOCALAPPDATA% or its Programs folder, as
    python\nitro\rlbot_find.py finds them: only RLBot v5 counts, an older RLBot does not. }
  RLBotPrograms = 'launcher.exe,rlbotgui.exe,RLBotServer.exe';
  RLBotFolder = 'RLBot5\bin\';
  { The Components page's lines, in [Components] order. }
  GpuItem = 1;
  RLBotItem = 2;
  { NitroLearn's own folders an uninstall looks for afterwards. }
  OwnFolders = '.venv,.tools,python,tools,crates';
  { Longer than this, Windows can fail on the paths deep inside the folder (install.ps1 says the same). }
  LongestFolder = 80;
  NoPowerShell = 'Setup could not start a part of Windows it needs (PowerShell). An antivirus or the rules of a work or school PC may block it: allow NitroLearn-Setup there, then press Retry.';
  UninstallKeys = 'Software\Microsoft\Windows\CurrentVersion\Uninstall\';
  MarkPending = #$00B7;
  MarkRunning = #$2026;
  MarkDone = #$2713;
  MarkFailed = #$2717;

var
  StepKeys, StepTexts, StepStates: TArrayOfString;
  Checklist: TNewMemo;
  LogFile, StopText, DoctorText, NoteText, OpensFrom: String;
  WizardMade, Succeeded, Stopping, CardShown, RLBotInstalled, NoCard, NoDriver, KeepUserFiles: Boolean;
  TypesChangedBefore, CancelBefore: TNotifyEvent;

{ ---------- the install folder ---------- }

function IsUserFolder(const Name: String): Boolean;
begin
  Result := Pos(',' + Lowercase(Name) + ',', ',' + UserFolders + ',') > 0;
end;

function IsUserFile(const Name: String): Boolean;
var
  Rest, Ending, Lower: String;
  Comma: Integer;
begin
  Result := False;
  Lower := Lowercase(Name);
  Rest := UserFileEnds + ',';
  while (Rest <> '') and not Result do
  begin
    Comma := Pos(',', Rest);
    Ending := Copy(Rest, 1, Comma - 1);
    Rest := Copy(Rest, Comma + 1, Length(Rest));
    if (Length(Lower) > Length(Ending)) and (Copy(Lower, Length(Lower) - Length(Ending) + 1, Length(Ending)) = Ending) then
      Result := True;
  end;
end;

{ The line in Windows' Apps list that belongs to a NitroLearn in Dir only: AppIdentity and the folder's mark. }
function OwnEntry(const Dir: String): String;
begin
  Result := '{#AppIdentity}-' + Copy(GetSHA256OfUnicodeString(AnsiLowercase(RemoveBackslashUnlessRoot(Dir))), 1, 12);
end;

{ Whether the entry AppIdentity (the only one until 1.0.10) is another folder's, with NitroLearn still in it. }
function EntryTaken(const Dir: String): Boolean;
var
  Where: String;
begin
  Result := False;
  if RegQueryStringValue(HKEY_CURRENT_USER, UninstallKeys + '{#AppIdentity}_is1', 'InstallLocation', Where) then
    Result := (Where <> '') and (CompareText(RemoveBackslashUnlessRoot(Where), RemoveBackslashUnlessRoot(Dir)) <> 0) and FileExists(AddBackslash(Where) + 'unins000.exe') and FileExists(AddBackslash(Where) + 'Install NitroLearn.cmd');
end;

function HasOwnEntry(const Dir: String): Boolean;
begin
  Result := RegKeyExists(HKEY_CURRENT_USER, UninstallKeys + OwnEntry(Dir) + '_is1');
end;

{ AppId. Before the wizard is there Setup asks for the last install's folder and parts: AppIdentity's. From
  then on it is the chosen folder's: AppIdentity, as every install until 1.0.10, unless a NitroLearn in
  another folder has it. An entry of its own stays the folder's, also once that other one is gone. }
function EntryId(Param: String): String;
begin
  Result := '{#AppIdentity}';
  if WizardMade then
    if HasOwnEntry(WizardDirValue) or EntryTaken(WizardDirValue) then
      Result := OwnEntry(WizardDirValue);
end;

function EntryName(Param: String): String;
begin
  Result := 'NitroLearn';
  if EntryId('') <> '{#AppIdentity}' then
    Result := Result + ' (' + RemoveBackslashUnlessRoot(WizardDirValue) + ')';
end;

{ A folder whose entry a second install took over (until 1.0.10) gets one of its own now. Its old uninstaller
  would remove the other folder's entry with it, so Setup writes a new one in its place. }
procedure DropOldUninstaller;
var
  Dir: String;
begin
  Dir := AddBackslash(WizardDirValue);
  if EntryTaken(Dir) and not HasOwnEntry(Dir) then
  begin
    DeleteFile(Dir + 'unins000.dat');
    DeleteFile(Dir + 'unins000.msg');
    DeleteFile(Dir + 'unins000.exe');
  end;
end;

{ An empty folder, or one an uninstall left: only the user's own folders and files, an update's copies of
  their changed files (in .tmp), and the note about them. }
function HoldsOnlyKeptFiles(const Dir: String): Boolean;
var
  Found: TFindRec;
begin
  Result := True;
  if FindFirst(AddBackslash(Dir) + '*', Found) then
  try
    repeat
      if (Found.Name <> '.') and (Found.Name <> '..') then
      begin
        if (Found.Attributes and DirectoryAttribute) <> 0 then
          Result := IsUserFolder(Found.Name) or (CompareText(Found.Name, '.tmp') = 0)
        else
          Result := (CompareText(Found.Name, KeptNote) = 0) or IsUserFile(Found.Name);
      end;
    until (not Result) or (not FindNext(Found));
  finally
    FindClose(Found);
  end;
end;

{ Whether OneDrive syncs Dir: the folders install.ps1 looks at too. }
function InOneDrive(const Dir: String): Boolean;
var
  Names: TArrayOfString;
  Synced: String;
  I: Integer;
begin
  Result := False;
  SetArrayLength(Names, 3);
  Names[0] := 'OneDrive';
  Names[1] := 'OneDriveConsumer';
  Names[2] := 'OneDriveCommercial';
  for I := 0 to GetArrayLength(Names) - 1 do
  begin
    Synced := GetEnv(Names[I]);
    if Synced <> '' then
      if Pos(Lowercase(AddBackslash(Synced)), Lowercase(AddBackslash(Dir))) = 1 then
        Result := True;
  end;
end;

{ Uninstalling removes the folder's contents, so it must be NitroLearn's own: new, empty, NitroLearn, or what
  an uninstall kept of it. A folder that can break the install (OneDrive, a very long path) is asked about,
  but not in a silent install, and not when NitroLearn is there already: another folder would leave the
  bots behind. }
{ Whether NitroLearn can be written into Dir (Windows keeps Program Files for administrators): tried with a
  file, and nothing of it is left. }
function CanWriteTo(const Dir: String): Boolean;
var
  Made: String;
begin
  Made := '';
  if not DirExists(Dir) then
    Made := Dir;
  Result := ForceDirectories(Dir) and SaveStringToFile(AddBackslash(Dir) + 'nitrolearn-setup.tmp', 'x', False);
  DeleteFile(AddBackslash(Dir) + 'nitrolearn-setup.tmp');
  if Made <> '' then
    RemoveDir(Made);
end;

function NextButtonClick(CurPageID: Integer): Boolean;
var
  Dir: String;
begin
  Result := True;
  if CurPageID = wpSelectDir then
  begin
    Dir := WizardDirValue;
    if DirExists(Dir) and not HoldsOnlyKeptFiles(Dir) and not FileExists(AddBackslash(Dir) + 'Install NitroLearn.cmd') then
    begin
      MsgBox('This folder already holds other files. Choose a new or empty folder for NitroLearn: uninstalling NitroLearn later removes its folder.', mbError, MB_OK);
      Result := False;
    end
    else if not CanWriteTo(Dir) then
    begin
      MsgBox('NitroLearn cannot write into this folder: Windows keeps it for other programs, or the drive is write-protected.' + #13#10#13#10 + 'Choose a folder of your own, such as ' + ExpandConstant('{localappdata}\Programs\NitroLearn') + '.', mbError, MB_OK);
      Result := False;
    end
    else if not WizardSilent and not FileExists(AddBackslash(Dir) + 'Install NitroLearn.cmd') then
    begin
      if InOneDrive(Dir) then
        Result := SuppressibleMsgBox('OneDrive syncs this folder. It would upload several GB and can break NitroLearn.' + #13#10#13#10 + 'Choose another folder?', mbConfirmation, MB_YESNO, IDNO) <> IDYES;
      if Result and (Length(RemoveBackslashUnlessRoot(Dir)) > LongestFolder) then
        Result := SuppressibleMsgBox('This folder''s path is very long, and Windows can fail on it during the install.' + #13#10#13#10 + 'Choose a shorter one?', mbConfirmation, MB_YESNO, IDNO) <> IDYES;
    end;
  end;
end;

{ ---------- a NitroLearn that is running ---------- }

{ The programs running from Dir (NitroLearn's Python, the dashboard, a training run in the background, an
  exported bot), as a list of names; '' when none. Setup's own uninstaller is left out. }
function RunningFrom(const Dir: String): String;
var
  Locator, Service, Items, Item: Variant;
  I: Integer;
  Prefix, Path, Name: String;
begin
  Result := '';
  Prefix := Lowercase(AddBackslash(Dir));
  try
    Locator := CreateOleObject('WbemScripting.SWbemLocator');
    Service := Locator.ConnectServer('.', 'root\CIMV2');
    Items := Service.ExecQuery('SELECT Name, ExecutablePath FROM Win32_Process');
    for I := 0 to Items.Count - 1 do
    begin
      Item := Items.ItemIndex(I);
      if not VarIsNull(Item.ExecutablePath) and not VarIsNull(Item.Name) then
      begin
        Path := Item.ExecutablePath;  { a Variant: stored in a String before any String function }
        Path := Lowercase(Path);
        Name := Item.Name;
        if (Copy(Path, 1, Length(Prefix)) = Prefix) and (Pos('unins', Lowercase(Name)) <> 1) and (Pos(', ' + Lowercase(Name) + ',', ', ' + Lowercase(Result) + ',') = 0) then
        begin
          if Result <> '' then
            Result := Result + ', ';
          Result := Result + Name;
        end;
      end;
    end;
  except
    Result := '';  { Windows could not say: nothing is blocked }
  end;
end;

{ Asks to stop NitroLearn while any of its programs run: True once none does, False when the user cancels. }
function NitroLearnStopped(const Dir, Doing: String): Boolean;
var
  Running: String;
begin
  Result := True;
  Running := RunningFrom(Dir);
  while Result and (Running <> '') do
  begin
    Result := SuppressibleMsgBox('NitroLearn is still running, so ' + Doing + ' would fail half way.' + #13#10#13#10 + 'Training goes on in the background after the window closes: open NitroLearn, press Stop and save on each bot that is training, then close NitroLearn. (Or restart the PC.)' + #13#10#13#10 + 'Then press Retry.', mbError, MB_RETRYCANCEL, IDCANCEL) = IDRETRY;
    if Result then
      Running := RunningFrom(Dir);
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := '';
  if DirExists(WizardDirValue) and not NitroLearnStopped(WizardDirValue, 'installing') then
    Result := 'NitroLearn is still running. Stop it, then run NitroLearn-Setup again.';
end;

function InitializeUninstall: Boolean;
begin
  Result := NitroLearnStopped(ExpandConstant('{app}'), 'uninstalling');
end;

{ ---------- the Components page: the graphics card ---------- }

function NvidiaCard: String;
var
  Output: TExecOutput;
  Code, I: Integer;
  Places: TArrayOfString;
begin
  Result := '';
  SetArrayLength(Places, 2);
  Places[0] := ExpandConstant('{sys}\nvidia-smi.exe');
  Places[1] := ExpandConstant('{commonpf64}\NVIDIA Corporation\NVSMI\nvidia-smi.exe');
  for I := 0 to GetArrayLength(Places) - 1 do
    if (Result = '') and FileExists(Places[I]) then
    try
      if ExecAndCaptureOutput(Places[I], '--query-gpu=name --format=csv,noheader', '', SW_HIDE, ewWaitUntilTerminated, Code, Output) then
        if (Code = 0) and (GetArrayLength(Output.StdOut) > 0) then
          Result := Trim(Output.StdOut[0]);
    except
      Result := '';
    end;
end;

{ An NVIDIA card Windows lists (also one running Windows' basic driver) when nvidia-smi gave no answer: its
  driver is missing or too old. VEN_10DE is NVIDIA's id in a device id. }
function NvidiaAdapterFound: Boolean;
var
  Output: TExecOutput;
  Code, I: Integer;
begin
  Result := False;
  try
    if ExecAndCaptureOutput(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'), '-NoProfile -NonInteractive -Command "Get-CimInstance Win32_VideoController | ForEach-Object { [string]$_.Name + [string]$_.PNPDeviceID }"', '', SW_HIDE, ewWaitUntilTerminated, Code, Output) then
      if Code = 0 then
        for I := 0 to GetArrayLength(Output.StdOut) - 1 do
          if (Pos('VEN_10DE', Uppercase(Output.StdOut[I])) > 0) or (Pos('NVIDIA', Uppercase(Output.StdOut[I])) > 0) then
            Result := True;
  except
    Result := False;
  end;
end;

function RLBotV5Found: Boolean;
var
  Bases: TArrayOfString;
  Rest, Name: String;
  Comma, I: Integer;
begin
  Result := False;
  SetArrayLength(Bases, 2);
  Bases[0] := ExpandConstant('{localappdata}');
  Bases[1] := ExpandConstant('{localappdata}\Programs');
  Rest := RLBotPrograms + ',';
  while (Rest <> '') and not Result do
  begin
    Comma := Pos(',', Rest);
    Name := Copy(Rest, 1, Comma - 1);
    Rest := Copy(Rest, Comma + 1, Length(Rest));
    for I := 0 to GetArrayLength(Bases) - 1 do
      if FileExists(AddBackslash(Bases[I]) + RLBotFolder + Name) then
        Result := True;
  end;
end;

{ A part this PC settles by itself: unticked and greyed, its line saying why. }
procedure SettleItem(Index: Integer; const Caption: String);
begin
  WizardForm.ComponentsList.ItemCaption[Index] := Caption;
  WizardForm.ComponentsList.Checked[Index] := False;
  WizardForm.ComponentsList.ItemEnabled[Index] := False;
end;

procedure SettleFoundParts;
var
  CountRoom: TNotifyEvent;
  Kind: Integer;
begin
  if NoCard and NoDriver then
    SettleItem(GpuItem, 'PyTorch for the graphics card: this PC has an NVIDIA card, but its driver is missing or does not answer, so the processor version is installed. Install the driver from nvidia.com/drivers, restart, then run this setup again')
  else if NoCard then
    SettleItem(GpuItem, 'PyTorch for the graphics card: no NVIDIA card was found, so the processor version is installed');
  if RLBotInstalled then
    SettleItem(RLBotItem, 'RLBot v5: already installed on this PC, NitroLearn finds it by itself');
  { The page counts the room again: the ticks taken away here would count for it, and for "not enough disk
    space", until someone clicked in the list. }
  CountRoom := WizardForm.ComponentsList.OnClickCheck;
  Kind := WizardForm.TypesCombo.ItemIndex;
  if CountRoom <> nil then
    CountRoom(WizardForm.ComponentsList);
  WizardForm.TypesCombo.ItemIndex := Kind;  { counting makes it "Custom" }
end;

procedure ShowCard;
var
  Card: String;
begin
  CardShown := True;
  if WizardForm.ComponentsList.Items.Count <= RLBotItem then
    Exit;
  Card := NvidiaCard;
  NoCard := Card = '';
  NoDriver := NoCard and NvidiaAdapterFound;
  if not NoCard then
    WizardForm.ComponentsList.ItemCaption[GpuItem] := 'PyTorch for the graphics card, ' + Card + ' (off: the slower processor version)';
  RLBotInstalled := RLBotV5Found;
  SettleFoundParts;
end;

{ Choosing a type ticks its parts again: the ones this PC settled stay as they are. }
procedure TypesChanged(Sender: TObject);
begin
  TypesChangedBefore(Sender);
  if CardShown then
    SettleFoundParts;
end;

{ ---------- the install: tools\install_steps.py through install.ps1, with a checklist ---------- }

function SelectedParts: String;
var
  Rest, Name: String;
  Comma: Integer;
begin
  Result := '';
  Rest := '{#Parts},';
  while Rest <> '' do
  begin
    Comma := Pos(',', Rest);
    Name := Copy(Rest, 1, Comma - 1);
    Rest := Copy(Rest, Comma + 1, Length(Rest));
    if WizardIsComponentSelected(Name) then
    begin
      if Result <> '' then
        Result := Result + ',';
      Result := Result + Name;
    end;
  end;
  if Result = '' then
    Result := 'none';
end;

procedure AddStep(const Key, Text: String);
var
  N: Integer;
begin
  N := GetArrayLength(StepKeys);
  SetArrayLength(StepKeys, N + 1);
  SetArrayLength(StepTexts, N + 1);
  SetArrayLength(StepStates, N + 1);
  StepKeys[N] := Key;
  StepTexts[N] := Text;
  StepStates[N] := '';
end;

{ The parts in the order install_steps.py does them; its "@@nitro <key> <state>" lines tick them. }
procedure ListSteps;
begin
  SetArrayLength(StepKeys, 0);
  SetArrayLength(StepTexts, 0);
  SetArrayLength(StepStates, 0);
  AddStep('pc', 'Checked this PC');
  AddStep('python', 'Python 3.11 in NitroLearn''s folder (nothing else on the PC changed)');
  if WizardIsComponentSelected('gpu') then
    AddStep('torch', 'PyTorch for the graphics card')
  else
    AddStep('torch', 'PyTorch for the processor');
  AddStep('core', 'NitroLearn''s core and programs');
  if WizardIsComponentSelected('rust') or WizardIsComponentSelected('dev') then
    AddStep('rust', 'Tools to build your own Rust rewards');
  AddStep('meshes', 'The arena files (from RLGym, hash checked)');
  if WizardIsComponentSelected('recordings') then
    AddStep('recordings', 'RocketSim''s game recordings');
  AddStep('check', 'Final check of everything');
  if WizardIsComponentSelected('desktop') then
    AddStep('shortcuts', 'Start menu and desktop shortcuts')
  else if WizardIsComponentSelected('start_menu') then
    AddStep('shortcuts', 'Start menu shortcut');
  if WizardIsComponentSelected('rlbot') then
    AddStep('rlbot', 'RLBot v5 (its own installer opens)');
end;

procedure ShowSteps;
var
  I, Done: Integer;
  Shown, Mark: String;
begin
  Shown := 'This takes about 20 minutes on a normal connection, longer on a slow one.' + #13#10 + 'PyTorch is most of the wait: the bar stands still while it downloads.' + #13#10 + 'Cancel stops it for now: what was downloaded is kept.' + #13#10#13#10;
  Done := 0;
  for I := 0 to GetArrayLength(StepKeys) - 1 do
  begin
    Mark := MarkPending;
    if StepStates[I] = 'start' then
      Mark := MarkRunning
    else if StepStates[I] = 'done' then
    begin
      Mark := MarkDone;
      Done := Done + 1;
    end
    else if StepStates[I] = 'fail' then
    begin
      Mark := MarkFailed;
      Done := Done + 1;
    end;
    Shown := Shown + Mark + ' ' + StepTexts[I] + #13#10;
  end;
  Checklist.Text := Shown;
  WizardForm.ProgressGauge.Position := Done;
end;

procedure SetStep(const Line: String);
var
  Space, I: Integer;
  Key, State: String;
begin
  Space := Pos(' ', Line);
  if Space = 0 then
    Exit;
  Key := Copy(Line, 1, Space - 1);
  State := Trim(Copy(Line, Space + 1, Length(Line)));
  for I := 0 to GetArrayLength(StepKeys) - 1 do
    if StepKeys[I] = Key then
      StepStates[I] := State;
  ShowSteps;
end;

{ Inno Setup turns its window off while it waits for a program: on again, so that Cancel can be pressed. }
function EnableWindow(Window: HWND; Enable: BOOL): BOOL;
  external 'EnableWindow@user32.dll stdcall';

procedure InstallOutput(const S: String; const Error, FirstLine: Boolean);
var
  Line: String;
begin
  EnableWindow(WizardForm.Handle, True);
  Line := Trim(S);
  SaveStringToFile(LogFile, S + #13#10, True);
  if Error then
    Exit;
  if Copy(Line, 1, 13) = '@@nitro open ' then
  begin
    OpensFrom := Copy(Line, 14, Length(Line));
    Exit;
  end;
  if Copy(Line, 1, 8) = '@@nitro ' then
  begin
    SetStep(Copy(Line, 9, Length(Line)));
    Exit;
  end;
  { The page shows the step and how far a long download is; every other line is only in the log. }
  if Copy(Line, 1, 4) = '==> ' then
  begin
    WizardForm.StatusLabel.Caption := Copy(Line, 5, Length(Line)) + '...';
    WizardForm.FilenameLabel.Caption := '';
  end
  else if (Pos(': still going, ', Line) > 0) or (Pos('Trying again in ', Line) > 0) then
    WizardForm.FilenameLabel.Caption := Line;
  if Copy(Line, 1, 15) = 'SETUP STOPPED: ' then
    StopText := Copy(Line, 16, Length(Line));
  if Copy(Line, 1, 12) = 'SETUP NOTE: ' then
    NoteText := NoteText + Copy(Line, 13, Length(Line)) + #13#10#13#10;
  if Copy(Line, 1, 28) = 'NitroLearn is installed, but' then
    DoctorText := Line;
end;

{ The release's files to install from: beside the setup (the release's files downloaded together and
  unzipped, NitroLearn-Setup.exe among them), else in a release-files folder beside it; '' for none. A
  folder that ends in a backslash (a drive) gets a dot, so the backslash cannot escape the closing quote. }
function ReleaseFilesFolder: String;
var
  Src: String;
begin
  Result := '';
  Src := ExpandConstant('{src}');
  if FileExists(AddBackslash(Src) + 'SHA256SUMS.txt') then
    Result := Src
  else if FileExists(AddBackslash(Src) + 'release-files\SHA256SUMS.txt') then
    Result := AddBackslash(Src) + 'release-files';
  if (Result <> '') and (Copy(Result, Length(Result), 1) = '\') then
    Result := Result + '.';
end;

{ How to open NitroLearn's folder: Windows hides AppData in its file windows, so the folder's address is
  given to paste into Run. }
function OpenFolderHint: String;
begin
  Result := 'To open the folder, press the Windows key and R together, paste this and press Enter:' + #13#10 + ExpandConstant('{app}');
end;

{ The last page's words on how to open NitroLearn, by the shortcuts install_steps.py found there (opens_from):
  none was chosen, or it could not be made, or the Start menu's opens another folder's NitroLearn. }
function HowToOpen: String;
begin
  if OpensFrom = 'start_menu' then
    Result := 'Open it from the Start menu any time.'
  else if OpensFrom = 'desktop' then
    Result := 'Open it with the NitroLearn shortcut on your desktop any time.'
  else
    Result := 'Open it with "Open the dashboard" in its Shortcuts folder. ' + OpenFolderHint;
end;

{ A stop's reason as the Retry box says it: the scripts' own words are for a run by hand, where the installer
  is started again. Another drive needs the wizard from its start, so Cancel. }
function ReasonWithRetry(const Reason: String): String;
begin
  Result := Reason;
  StringChangeEx(Result, ', or install NitroLearn on a drive with more room, then run the installer again', ' and press Retry, or press Cancel and install NitroLearn on a drive with more room', True);
  StringChangeEx(Result, ', or put NitroLearn on a drive with more room, then run the installer again', ' and press Retry, or press Cancel and install NitroLearn on a drive with more room', True);
  StringChangeEx(Result, 'run the installer again', 'press Retry', True);
  StringChangeEx(Result, 'Run the installer again', 'Press Retry', True);
end;

{ A note as the setup says it: the person started NitroLearn-Setup, not an installer in the folder. }
function NoteFromSetup(const Note: String): String;
begin
  Result := Note;
  StringChangeEx(Result, 'run the installer again', 'run NitroLearn-Setup again', True);
end;

{ Shows the log in its folder, for someone who asks for help. }
procedure OfferLog;
var
  Code: Integer;
begin
  if FileExists(LogFile) and (SuppressibleMsgBox('Do you want help with this?' + #13#10#13#10 + 'Yes shows the file install-log.txt: send it in NitroLearn''s Discord (https://discord.gg/MNGn6vKPMC) and someone can tell you what went wrong. Look it over first: it can name folders on this PC.', mbConfirmation, MB_YESNO, IDNO) = IDYES) then
    Exec(ExpandConstant('{win}\explorer.exe'), '/select,"' + LogFile + '"', '', SW_SHOWNORMAL, ewNoWait, Code);
end;

function StopFile: String;
begin
  Result := ExpandConstant('{app}\.tmp\stop-setup');
end;

{ Cancel while the parts are set up. Inno Setup cannot end that program, so it is asked to: install.ps1 and
  tools\install_steps.py look for this file twice a second. }
procedure StopSteps(Sender: TObject);
begin
  if MsgBox('Stop setting up NitroLearn?' + #13#10#13#10 + 'What was downloaded is kept: run NitroLearn-Setup again later and it carries on from there. Any bots you have are safe.', mbConfirmation, MB_YESNO or MB_DEFBUTTON2) <> IDYES then
    Exit;
  ForceDirectories(ExtractFileDir(StopFile));
  Stopping := SaveStringToFile(StopFile, 'stop', False);
  WizardForm.CancelButton.Enabled := not Stopping;
  if Stopping then
    WizardForm.StatusLabel.Caption := 'Stopping...';
end;

{ True when it stopped and the person pressed Retry: to be run again, which carries on from what is there. }
function RunInstallSteps: Boolean;
var
  Params, Folder: String;
  Code, I: Integer;
begin
  Result := False;
  StopText := '';
  NoteText := '';
  DoctorText := '';
  OpensFrom := '';
  LogFile := ExpandConstant('{app}\install-log.txt');
  DeleteFile(LogFile);
  Stopping := False;
  DeleteFile(StopFile);
  ListSteps;
  WizardForm.ProgressGauge.Min := 0;
  WizardForm.ProgressGauge.Max := GetArrayLength(StepKeys);
  Checklist.Visible := True;
  ShowSteps;
  CancelBefore := WizardForm.CancelButton.OnClick;
  WizardForm.CancelButton.OnClick := @StopSteps;
  WizardForm.CancelButton.Enabled := True;
  WizardForm.PageDescriptionLabel.Caption := 'PyTorch is a big download, so it can take a while.';
  WizardForm.StatusLabel.Caption := 'Downloading and setting up NitroLearn''s parts...';
  WizardForm.FilenameLabel.Caption := '';
  Params := '-NoProfile -ExecutionPolicy Bypass -File "' + ExpandConstant('{app}\install.ps1') + '" -Parts "' + SelectedParts + '" -NoLaunch -Progress';
  { The release's files beside the setup: installed from them before anything is downloaded (offline, or a
    trial build). }
  Folder := ReleaseFilesFolder;
  if Folder <> '' then
    Params := Params + ' -Bundles "' + Folder + '"';
  Code := -1;
  try
    if not ExecAndLogOutput(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'), Params, ExpandConstant('{app}'), SW_SHOWNORMAL, ewWaitUntilTerminated, Code, @InstallOutput) then
    begin
      SaveStringToFile(LogFile, 'powershell.exe could not be started: ' + SysErrorMessage(Code) + #13#10, True);
      StopText := NoPowerShell;
    end;
  except
    SaveStringToFile(LogFile, GetExceptionMessage + #13#10, True);
    StopText := NoPowerShell;
  end;
  WizardForm.CancelButton.OnClick := CancelBefore;
  DeleteFile(StopFile);
  Succeeded := Code = 0;
  if Succeeded then
  begin
    for I := 0 to GetArrayLength(StepKeys) - 1 do
      if StepStates[I] = '' then
        StepStates[I] := 'done';  { nothing to do: it was there already }
    ShowSteps;
  end
  else
  begin
    for I := 0 to GetArrayLength(StepKeys) - 1 do
      if StepStates[I] = 'start' then
        StepStates[I] := 'fail';  { the step it stopped in }
    ShowSteps;
  end;
  { What the install could not do as chosen (PyTorch for the processor in place of the graphics card's,
    the driver to update): said once it is done. }
  if (Succeeded or (DoctorText <> '')) and (NoteText <> '') then
    SuppressibleMsgBox('NitroLearn is installed. Please read this:' + #13#10#13#10 + NoteFromSetup(NoteText) + 'If you need help, NitroLearn''s Help page has a report to copy.', mbInformation, MB_OK, IDOK);
  if not Succeeded then
  begin
    if DoctorText <> '' then
      SuppressibleMsgBox('NitroLearn is installed, but its final check found something to fix.' + #13#10#13#10 + 'Open NitroLearn (Finish opens it) and press "Check this PC" at the top: it says what, with the button that fixes it.', mbInformation, MB_OK, IDOK)
    else if not Stopping then
    begin
      if StopText = '' then
        StopText := 'Something unexpected stopped setup. Press Retry.';
      Result := SuppressibleMsgBox('Setup stopped: ' + ReasonWithRetry(StopText) + #13#10#13#10 + 'Retry carries on from here. Cancel ends setup. Any bots you have are safe.', mbError, MB_RETRYCANCEL, IDCANCEL) = IDRETRY;
      if not Result then
        OfferLog;
    end;
  end;
  WizardForm.CancelButton.Enabled := True;
end;

{ NitroLearn opens after a good install, or one whose final check only found something to fix. }
function InstallSucceeded: Boolean;
begin
  Result := Succeeded or (DoctorText <> '');
end;

procedure InitializeWizard;
begin
  WizardMade := True;
  Checklist := TNewMemo.Create(WizardForm);
  Checklist.Parent := WizardForm.InstallingPage;
  Checklist.Left := WizardForm.ProgressGauge.Left;
  Checklist.Width := WizardForm.ProgressGauge.Width;
  Checklist.Top := WizardForm.ProgressGauge.Top + WizardForm.ProgressGauge.Height + ScaleY(12);
  Checklist.Height := WizardForm.InstallingPage.ClientHeight - Checklist.Top - ScaleY(4);
  Checklist.ReadOnly := True;
  Checklist.ScrollBars := ssVertical;
  Checklist.Font.Name := 'Consolas';
  Checklist.Visible := False;
  TypesChangedBefore := WizardForm.TypesCombo.OnChange;
  WizardForm.TypesCombo.OnChange := @TypesChanged;
end;

procedure CurPageChanged(CurPageID: Integer);
begin
  if (CurPageID = wpSelectComponents) and not CardShown then
    ShowCard;
  { A stopped install says so; a finished one how to open it. }
  if (CurPageID = wpFinished) and Stopping and not InstallSucceeded then
  begin
    WizardForm.FinishedHeadingLabel.Caption := 'You stopped setup';
    WizardForm.FinishedLabel.Caption := 'NitroLearn is not ready to use yet. What was downloaded is kept, and any bots you have are safe.' + #13#10#13#10 + 'To carry on, run NitroLearn-Setup again and choose the same folder.'
  end
  else
  if (CurPageID = wpFinished) and not InstallSucceeded then
  begin
    WizardForm.FinishedHeadingLabel.Caption := 'Setup did not finish';
    WizardForm.FinishedLabel.Caption := 'Setup stopped before NitroLearn was fully installed (the message before this page said why). What was downloaded is kept, and any bots you have are safe. To carry on, run NitroLearn-Setup again and choose the same folder.'
  end
  else if CurPageID = wpFinished then
  begin
    WizardForm.FinishedLabel.Caption := 'NitroLearn is installed. ' + HowToOpen + #13#10#13#10 + 'The first time it opens, a short welcome walks you through making your first bot.';
    { With the folder's address above there is no room for more. }
    if (OpensFrom = 'start_menu') or (OpensFrom = 'desktop') then
      WizardForm.FinishedLabel.Caption := WizardForm.FinishedLabel.Caption + #13#10#13#10 + 'To uninstall, use Windows'' Settings > Apps. It asks whether to keep your bots first.';
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Again: Boolean;
begin
  if CurStep = ssInstall then
    DropOldUninstaller;
  if CurStep = ssPostInstall then
    repeat
      Again := RunInstallSteps;
    until not Again;
end;

{ ---------- uninstall: the user's own folders stay unless they say otherwise ---------- }

{ The note left beside the folders an uninstall kept, so the folder says what it holds. }
procedure WriteKeptNote(const App: String);
var
  Rest, Name, Kept: String;
  Comma: Integer;
begin
  Kept := '';
  Rest := UserFolders + ',';
  while Rest <> '' do
  begin
    Comma := Pos(',', Rest);
    Name := Copy(Rest, 1, Comma - 1);
    Rest := Copy(Rest, Comma + 1, Length(Rest));
    if DirExists(AddBackslash(App) + Name) then
    begin
      if Kept <> '' then
        Kept := Kept + ', ';
      Kept := Kept + Name;
    end;
  end;
  if DirExists(AddBackslash(App) + UpdateBackups) then
  begin
    if Kept <> '' then
      Kept := Kept + ', ';
    Kept := Kept + UpdateBackups + ': your changed copies of NitroLearn''s files';
  end;
  if Kept <> '' then
    SaveStringToFile(AddBackslash(App) + KeptNote, 'NitroLearn was uninstalled, and your bots and settings were kept in this folder (' + Kept + ').' + #13#10#13#10 + 'To use them again, install NitroLearn into this same folder: NitroLearn-Setup accepts it.' + #13#10 + 'To get rid of them, delete this folder.' + #13#10, False);
end;

{ Setup's own uninstaller files: unins000.exe, unins000.dat (to unins999). }
function IsUninstaller(const Name: String): Boolean;
begin
  Result := (CompareText(Copy(Name, 1, 5), 'unins') = 0) and (Pos('.', Name) = 9);
end;

{ The files at the top of App: all of them, or (KeepUsers) all but the user's own (IsUserFile). Setup's own
  uninstaller files (unins000.exe, .dat) are left to the uninstaller, which removes them last. }
procedure RemoveTopFiles(const App: String; KeepUsers: Boolean);
var
  Found: TFindRec;
  Names: TArrayOfString;
  I, N: Integer;
begin
  N := 0;
  if FindFirst(AddBackslash(App) + '*', Found) then
  try
    repeat
      if ((Found.Attributes and DirectoryAttribute) = 0) and not IsUninstaller(Found.Name) and not (KeepUsers and IsUserFile(Found.Name)) then
      begin
        SetArrayLength(Names, N + 1);
        Names[N] := Found.Name;
        N := N + 1;
      end;
    until not FindNext(Found);
  finally
    FindClose(Found);
  end;
  for I := 0 to N - 1 do
    DeleteFile(AddBackslash(App) + Names[I]);
end;

{ Everything in Dir but its entry named Keep. }
procedure RemoveAllBut(const Dir, Keep: String);
var
  Found: TFindRec;
  Names: TArrayOfString;
  I, N: Integer;
begin
  N := 0;
  if FindFirst(AddBackslash(Dir) + '*', Found) then
  try
    repeat
      if (Found.Name <> '.') and (Found.Name <> '..') and (CompareText(Found.Name, Keep) <> 0) then
      begin
        SetArrayLength(Names, N + 1);
        Names[N] := Found.Name;
        N := N + 1;
      end;
    until not FindNext(Found);
  finally
    FindClose(Found);
  end;
  for I := 0 to N - 1 do
    if DirExists(AddBackslash(Dir) + Names[I]) then
      DelTree(AddBackslash(Dir) + Names[I], True, True, True)
    else
      DeleteFile(AddBackslash(Dir) + Names[I]);
end;

{ .tmp: all of it, or (KeepUsers) all but an update's copies of the files the user had changed. }
procedure RemoveTemporary(const App: String; KeepUsers: Boolean);
begin
  if KeepUsers and DirExists(AddBackslash(App) + UpdateBackups) then
  begin
    RemoveAllBut(AddBackslash(App) + '.tmp', 'update');
    RemoveAllBut(AddBackslash(App) + '.tmp\update', 'replaced');
  end
  else
    DelTree(AddBackslash(App) + '.tmp', True, True, True);
end;

{ NitroLearn's own folders an uninstall could not delete (a file in them was in use), or ''. }
function LeftBehind(const App: String): String;
var
  Rest, Name: String;
  Comma: Integer;
begin
  Result := '';
  Rest := OwnFolders + ',';
  while Rest <> '' do
  begin
    Comma := Pos(',', Rest);
    Name := Copy(Rest, 1, Comma - 1);
    Rest := Copy(Rest, Comma + 1, Length(Rest));
    if DirExists(AddBackslash(App) + Name) then
    begin
      if Result <> '' then
        Result := Result + ', ';
      Result := Result + Name;
    end;
  end;
end;

procedure DeleteLeftBehind(const App: String);
var
  Rest: String;
  Comma: Integer;
begin
  Rest := OwnFolders + ',';
  while Rest <> '' do
  begin
    Comma := Pos(',', Rest);
    DelTree(AddBackslash(App) + Copy(Rest, 1, Comma - 1), True, True, True);
    Rest := Copy(Rest, Comma + 1, Length(Rest));
  end;
  RemoveDir(App);
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Rest, Name, App, Left: String;
  Comma: Integer;
begin
  App := ExpandConstant('{app}');
  if CurUninstallStep = usUninstall then
    KeepUserFiles := SuppressibleMsgBox('Keep your bots and settings?' + #13#10#13#10 + 'Yes: your trained bots, settings files, packed bots and replays (the folders runs, my-settings, packs, replays and bots) stay in ' + App + '.' + #13#10 + 'No: they are deleted with NitroLearn.' + #13#10#13#10 + 'RLBot is a separate program and is not touched.', mbConfirmation, MB_YESNO, IDYES) <> IDNO;
  if CurUninstallStep = usPostUninstall then
  begin
    RemoveTopFiles(App, KeepUserFiles);
    RemoveTemporary(App, KeepUserFiles);
    if KeepUserFiles then
      WriteKeptNote(App)
    else
    begin
      Rest := UserFolders + ',';
      while Rest <> '' do
      begin
        Comma := Pos(',', Rest);
        Name := Copy(Rest, 1, Comma - 1);
        Rest := Copy(Rest, Comma + 1, Length(Rest));
        DelTree(AddBackslash(App) + Name, True, True, True);
      end;
    end;
    RemoveDir(App);
    Left := LeftBehind(App);
    while Left <> '' do
    begin
      if SuppressibleMsgBox('Some of NitroLearn''s files could not be deleted: a program is still using them.' + #13#10#13#10 + 'Close every program that may use them, then press Retry.' + #13#10#13#10 + 'Cancel leaves them. They do no harm; after a restart of the PC you can delete these folders in ' + App + ': ' + Left + '.', mbError, MB_RETRYCANCEL, IDCANCEL) <> IDRETRY then
        Break;
      DeleteLeftBehind(App);
      Left := LeftBehind(App);
    end;
  end;
  if (CurUninstallStep = usDone) and KeepUserFiles then
    SuppressibleMsgBox('Your bots and settings are still in ' + App + '.' + #13#10#13#10 + 'Install NitroLearn into that folder again and they are there, as you left them.', mbInformation, MB_OK, IDOK);
end;
