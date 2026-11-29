param([string]$Mode='suite', [int]$ServerPid=0, [string]$Event='Close')
$ErrorActionPreference='Stop'
Add-Type @'
using System;
using System.Runtime.InteropServices;
public static class ConsoleProbe {
 [StructLayout(LayoutKind.Sequential, CharSet=CharSet.Unicode)] public struct STARTUPINFO {
 public int cb; public string reserved, desktop, title; public int x,y,xSize,ySize,xChars,yChars,fill,flags; public short show,reserved2; public IntPtr reservedPtr,hIn,hOut,hErr;
 }
 [StructLayout(LayoutKind.Sequential)] public struct PI {public IntPtr process,thread; public int pid,tid;}
 [DllImport("kernel32.dll",CharSet=CharSet.Unicode,SetLastError=true)] static extern bool CreateProcess(string app,System.Text.StringBuilder command,IntPtr a,IntPtr b,bool inherit,uint flags,IntPtr env,string cwd,ref STARTUPINFO si,out PI pi);
 [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr handle);
 [DllImport("kernel32.dll",SetLastError=true)] static extern bool GetExitCodeProcess(IntPtr handle,out uint code);
 static readonly System.Collections.Generic.Dictionary<int,IntPtr> processes=new System.Collections.Generic.Dictionary<int,IntPtr>();
 public static uint ExitCode(int pid){uint code;if(!GetExitCodeProcess(processes[pid],out code))throw new Exception("GetExitCodeProcess: "+Marshal.GetLastWin32Error());if(code==259)throw new Exception("Process is still active");return code;}
 public static void Release(int pid){IntPtr handle;if(processes.TryGetValue(pid,out handle)){CloseHandle(handle);processes.Remove(pid);}}
 [DllImport("kernel32.dll",SetLastError=true)] static extern bool AttachConsole(uint pid);
 [DllImport("kernel32.dll")] static extern bool FreeConsole();
 [DllImport("kernel32.dll")] static extern IntPtr GetConsoleWindow();
 [DllImport("kernel32.dll",SetLastError=true)] static extern bool GenerateConsoleCtrlEvent(uint kind,uint group);
 [DllImport("kernel32.dll")] static extern bool SetConsoleCtrlHandler(IntPtr handler,bool add);
 [DllImport("user32.dll",SetLastError=true)] static extern bool PostMessage(IntPtr hwnd,uint message,IntPtr w,IntPtr l);
 public static int Start(string exe,string args,string cwd,string title) {
 var si=new STARTUPINFO();si.cb=Marshal.SizeOf(si);si.title=title;PI pi;
 if(!CreateProcess(exe,new System.Text.StringBuilder("\""+exe+"\" "+args),IntPtr.Zero,IntPtr.Zero,false,0x10,IntPtr.Zero,cwd,ref si,out pi))throw new Exception("CreateProcess: "+Marshal.GetLastWin32Error());
 CloseHandle(pi.thread);processes.Add(pi.pid,pi.process);return pi.pid;
 }
 public static void Signal(int pid,bool close) {
 FreeConsole();if(!AttachConsole((uint)pid))throw new Exception("AttachConsole: "+Marshal.GetLastWin32Error());
 if(close){var hwnd=GetConsoleWindow();FreeConsole();if(hwnd==IntPtr.Zero)throw new Exception("No child console HWND");if(!PostMessage(hwnd,0x10,IntPtr.Zero,IntPtr.Zero))throw new Exception("WM_CLOSE: "+Marshal.GetLastWin32Error());}
 else {SetConsoleCtrlHandler(IntPtr.Zero,true);if(!GenerateConsoleCtrlEvent(0,0))throw new Exception("CTRL_C: "+Marshal.GetLastWin32Error());System.Threading.Thread.Sleep(100);FreeConsole();}
 }
}
'@
if($Mode -eq 'signal'){[ConsoleProbe]::Signal($ServerPid,$Event -eq 'Close');exit 0}
$root=(Get-Location).Path
$results=Join-Path $root 'results'
$all=[System.Collections.Generic.List[object]]::new()
function Run-Case([string]$arm,[string]$scenario,[int]$port) {
 $prefix=Join-Path $results "$arm-$scenario"
 $source=Join-Path $root $arm
 $exe=Join-Path $source 'build/debug/bin/audiocpp_server.exe'
 $config=@{host='127.0.0.1';port=$port;backend='cpu';threads=4;ui=$false;models=@(@{id='pocket-small';family='pocket_tts_small';task='tts';mode='offline';path=$env:MODEL_PATH;default_voice_preset=@{voice_id='alba'}})}
 $config|ConvertTo-Json -Depth 8|Set-Content "$prefix-config.json"
 $child=$null;$client=$null;$task=$null
 try {
  $childId=[ConsoleProbe]::Start($exe,"--config `"$prefix-config.json`" --log --log-file `"$prefix.log`"",$source,"audio-console-$arm-$scenario")
  $child=[System.Diagnostics.Process]::GetProcessById($childId)
  $ready=$false
  for($i=0;$i -lt 180;$i++){
   if($child.HasExited){throw "Server exited before readiness: $($child.ExitCode)"}
   try{$health=Invoke-RestMethod "http://127.0.0.1:$port/health" -TimeoutSec 2;if($health.status -eq 'ok'){$ready=$true;break}}catch{}
   Start-Sleep -Milliseconds 500
  }
  if(!$ready){throw 'Server readiness timeout'}
  $health|ConvertTo-Json|Set-Content "$prefix-health.json"
  if($scenario -eq 'active'){
   $client=[System.Net.Http.HttpClient]::new();$client.Timeout=[TimeSpan]::FromMinutes(3)
   $text=('This is a real speech generation request used to check safe shutdown while the model is still working. ' * 20)
   $body=@{model='pocket-small';input=$text;voice='alba';seed=42;options=@{max_frames=1000}}|ConvertTo-Json -Depth 5
   $body|Set-Content "$prefix-request.json"
   $content=[System.Net.Http.StringContent]::new($body,[System.Text.Encoding]::UTF8,'application/json')
   $task=$client.PostAsync("http://127.0.0.1:$port/v1/audio/speech",$content)
   $started=$false
   for($i=0;$i -lt 600;$i++){
    if($task.IsCompleted){throw "Request finished before shutdown signal: $($task.Status)"}
    if((Test-Path "$prefix.log") -and ((Get-Content "$prefix.log" -Raw) -match 'pocket_tts_small.voice_state.cache_hit')){$started=$true;break}
    Start-Sleep -Milliseconds 100
   }
   if(!$started){throw 'No model execution marker before timeout'}
  }
  $pending=($null -ne $task -and !$task.IsCompleted)
  $watch=[System.Diagnostics.Stopwatch]::StartNew()
  $helper=[System.Diagnostics.ProcessStartInfo]::new('pwsh')
  foreach($arg in @('-NoProfile','-File',$PSCommandPath,'-Mode','signal','-ServerPid',"$childId",'-Event',$(if($scenario -eq 'ctrl-c'){'CtrlC'}else{'Close'}))){$helper.ArgumentList.Add($arg)}
  $helper.UseShellExecute=$false;$helper.RedirectStandardOutput=$true;$helper.RedirectStandardError=$true
  $sender=[System.Diagnostics.Process]::Start($helper)
  if(!$sender.WaitForExit(15000)){throw 'Signal helper timeout'}
  ($sender.StandardOutput.ReadToEnd()+$sender.StandardError.ReadToEnd())|Set-Content "$prefix-signal.log"
  if($sender.ExitCode -ne 0){throw "Signal helper failed: $($sender.ExitCode)"}
  if(!$child.WaitForExit(15000)){throw 'Server did not exit after console event'}
  $watch.Stop();$log=Get-Content "$prefix.log" -Raw
  $exitCode=[ConsoleProbe]::ExitCode($childId)
  $row=[ordered]@{arm=$arm;scenario=$scenario;exit_code=$exitCode;exit_hex=('0x{0:X8}' -f $exitCode);exit_ms=$watch.Elapsed.TotalMilliseconds;request_pending_at_signal=$pending;shutdown_line=($log -match 'console control event received; shutting down');request_completed=($log -match 'session.wall_ms')}
  if($task -and $task.IsCompletedSuccessfully){$row.request_http_status=[int]$task.Result.StatusCode}
  $all.Add([pscustomobject]$row)
 }catch{$all.Add([pscustomobject]@{arm=$arm;scenario=$scenario;error=$_.Exception.ToString()})}
 finally{if($child -and !$child.HasExited){$child.Kill($true);$child.WaitForExit()};if($client){$client.Dispose()};if($child){[ConsoleProbe]::Release($child.Id)}}
 $all|ConvertTo-Json -Depth 6|Set-Content (Join-Path $results 'results.json')
}
Run-Case 'baseline' 'idle' 19056
Run-Case 'candidate' 'idle' 19057
Run-Case 'baseline' 'active' 19058
Run-Case 'candidate' 'active' 19059
Run-Case 'candidate' 'ctrl-c' 19060
$all|Format-Table -AutoSize
if(@($all|Where-Object {$_.error}).Count){throw 'One or more scenarios could not be executed; inspect results.json'}
if(@($all|Where-Object {$_.arm -eq 'candidate' -and ($_.exit_code -ne 0 -or !$_.shutdown_line)}).Count){throw 'Candidate shutdown check failed'}
