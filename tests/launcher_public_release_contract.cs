using System;
using System.Collections.Generic;
using System.Drawing;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Threading;
using System.Windows.Forms;
using ASMRAutoTrimmer;
public static class PublicReleaseContract {
    sealed class QuietForm:MainForm {protected override bool ShowWithoutActivation {get{return true;}}}
    [DllImport("user32.dll")]static extern bool PrintWindow(IntPtr hwnd,IntPtr dc,uint flags);
    static object Call(MainForm f,string n,params object[] a){return typeof(MainForm).GetMethod(n,BindingFlags.NonPublic|BindingFlags.Instance).Invoke(f,a);}
    static T Field<T>(MainForm f,string n){return (T)typeof(MainForm).GetField(n,BindingFlags.NonPublic|BindingFlags.Instance).GetValue(f);}
    static void Set(MainForm f,string n,object v){typeof(MainForm).GetField(n,BindingFlags.NonPublic|BindingFlags.Instance).SetValue(f,v);}
    static void Check(bool b,string why){if(!b)throw new Exception(why);}
    static void Pump(){Application.DoEvents();Thread.Sleep(80);Application.DoEvents();}
    static void Capture(MainForm f,string path){Pump();using(var bmp=new Bitmap(f.Width,f.Height))using(var g=Graphics.FromImage(bmp)){var dc=g.GetHdc();try{Check(PrintWindow(f.Handle,dc,2),"PrintWindow failed");}finally{g.ReleaseHdc(dc);}bmp.Save(path,System.Drawing.Imaging.ImageFormat.Png);}}
    [STAThread]public static void Main(string[] args){Application.EnableVisualStyles();Application.SetCompatibleTextRenderingDefault(false);using(var f=new QuietForm()){
       if(args[0]=="managed"){
           foreach(var key in new[]{"ASMR_PYTHON","ASMR_MODEL_ROOT","ASMR_M2D_REPO","ASMR_AUDIOSETFIT_SRC","ASMR_M2D_CHECKPOINT","ASMR_M2D_TORCHSCRIPT"})Environment.SetEnvironmentVariable(key,null);
           string app=args[1];string rt=Path.Combine(app,"0.8.0");Set(f,"AppBase",app);Set(f,"ReuseProfilePath",Path.Combine(app,"reuse-profile.env"));Set(f,"RuntimeRoot",rt);var handle=f.Handle;
           Check(!File.Exists(Path.Combine(app,"reuse-profile.env")),"fixture explicitly configured");Check(!MainForm.RuntimePayloadMatches(rt),"fixture target already installed");
           Call(f,"EnsureRuntimeFiles");Check(MainForm.RuntimePayloadMatches(rt),"verified new runtime missing");
           var reuse=Call(f,"LoadReusableProfile",true,false);Check(reuse!=null,"no valid auto-discovered older managed runtime");
           var source=(string)reuse.GetType().GetField("Source").GetValue(reuse);Check(source=="managed runtime 0.7.0","wrong automatic managed source "+source);
           Call(f,"RunVerifyWithProfile",reuse);Check((bool)Call(f,"IsEnvironmentReady"),"auto-managed ready check failed");
           Check(!File.Exists(Path.Combine(app,"reuse-profile.env")),"managed fallback unexpectedly wrote external profile");Console.WriteLine("OLDER_MANAGED_RUNTIME_AUTO_REUSE_AND_VERIFY_PASS");return;
       }
       f.ShowInTaskbar=false;f.StartPosition=FormStartPosition.Manual;f.Location=new Point(-12000,-12000);f.Show();f.Location=new Point(-12000,-12000);Pump();
       string[] picks={@"C:\Audio\Demo\example-01.wav",@"C:\Audio\Demo\example-02.wav"};Field<TextBox>(f,"inputBox").Text="已选择 2 条音频 · example-01.wav 等";Set(f,"pickedInputs",picks);Field<TextBox>(f,"outputBox").Text=@"C:\Audio\Demo\_ASMR_processed";
       Call(f,"RefreshJobPresentation");Call(f,"BeginJobPresentation");
       foreach(var line in new[]{"[processing] mode=nextgen format=flac","NextGen 完成: example-01.wav | KEEP 4 段 / 87.3% | 决策 2.1s + 渲染 1.3s","NextGen 完成: example-02.wav | KEEP 3 段 / 82.1% | 决策 1.8s + 渲染 1.1s","[summary] ok=2 rejected=0 failed=0","[done] 全部完成。"})Call(f,"Append",line);
       Call(f,"EndJobPresentation",true);Call(f,"SetGpu",true);Call(f,"SetStatus","环境就绪");Pump();Check(Field<TextBox>(f,"logBox").Text.Contains("成功 2 条")&&!Field<TextBox>(f,"logBox").Text.Contains("Runtime:"),"public screenshot not concise");
       Capture(f,Path.Combine(args[1],"workspace-dark.png"));Field<Button>(f,"themeButton").PerformClick();Capture(f,Path.Combine(args[1],"workspace-light.png"));Console.WriteLine("SANITIZED_NATIVE_PUBLIC_SCREENSHOTS_PASS");
    }}
}