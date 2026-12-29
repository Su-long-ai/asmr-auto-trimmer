using System;
using System.IO;
using System.Reflection;
using System.Windows.Forms;
using ASMRAutoTrimmer;
public static class ReleaseIdentityContract
{
    sealed class QuietForm:MainForm { protected override bool ShowWithoutActivation { get { return true; } } }
    static void Check(bool b,string m){if(!b)throw new Exception(m);}
    static void Set(MainForm f,string n,object value){typeof(MainForm).GetField(n,BindingFlags.Instance|BindingFlags.NonPublic).SetValue(f,value);}
    static T Get<T>(MainForm f,string n){return (T)typeof(MainForm).GetField(n,BindingFlags.Instance|BindingFlags.NonPublic).GetValue(f);}
    static object Call(MainForm f,string n,params object[] args){return typeof(MainForm).GetMethod(n,BindingFlags.Instance|BindingFlags.NonPublic).Invoke(f,args);}
    static void Reject(string archive,string root){bool rejected=false;try{MainForm.ApplyVerifiedRuntimeArchive(archive,root);}catch(InvalidDataException){rejected=true;}Check(rejected,"invalid archive accepted");Check(File.ReadAllText(Path.Combine(root,"VERSION"))=="0.7.6","invalid archive wrote into old runtime");Check(File.ReadAllText(Path.Combine(root,"engine.py"))=="old-engine","invalid archive changed old runtime engine");}
    [STAThread]
    public static void Main(string[] args)
    {
        if(args[0]=="local-install"){
            Application.EnableVisualStyles();Application.SetCompatibleTextRenderingDefault(false);
            using(var f=new QuietForm()){
                var handle=f.Handle;
                string actual=(string)typeof(MainForm).GetField("RuntimeRoot",BindingFlags.Instance|BindingFlags.NonPublic).GetValue(f);
                Check(actual==args[1],"formal runtime path mismatch");
                Check(!MainForm.RuntimePayloadMatches(actual),"target unexpectedly installed");
                Call(f,"EnsureRuntimeFiles");Check(MainForm.RuntimePayloadMatches(actual),"local verified package identity mismatch");
                var reuse=Call(f,"LoadReusableProfile",true,false);Check(reuse!=null,"profile cannot be reused");
                try{Call(f,"RunVerifyWithProfile",reuse);}catch{Console.Error.WriteLine(Get<TextBox>(f,"logBox").Text);throw;}
                Check((bool)Call(f,"IsEnvironmentReady"),"formal local runtime not ready");
                Console.WriteLine("FORMAL_LOCAL_RUNTIME_INSTALL_PASS");
            }
            return;
        }
        if(args[0]=="root-selection"){
            string app=args[1];Directory.CreateDirectory(app);
            var choose=typeof(MainForm).GetMethod("SelectRuntimeRoot",BindingFlags.Static|BindingFlags.NonPublic);
            Check(choose!=null,"runtime root chooser missing");
            Func<string> selected=delegate{return (string)choose.Invoke(null,new object[]{app});};
            var fresh=Path.Combine(app,"0.7.8");var previous=Path.Combine(app,"0.7.6");var legacy=Path.Combine(app,"0.7.0");
            Check(selected()==fresh,"fresh installation path");
            Directory.CreateDirectory(previous);Check(selected()==fresh,"legacy runtime must remain untouched");
            Directory.CreateDirectory(fresh);Check(selected()==fresh,"existing current runtime should be reused");
            Directory.CreateDirectory(legacy);Check(selected()==fresh,"legacy runtime must not be overwritten");
            Console.WriteLine("RELEASE_RUNTIME_ROOT_SELECTION_PASS");return;
        }
        if(args[0]=="verify-apply"){
            string zip=args[1],root=args[2],expected=args[3];
            Check(!MainForm.RuntimePayloadMatches(root),"other version incorrectly recognized as current");
            MainForm.ApplyVerifiedRuntimeArchive(zip,root);
            Check(MainForm.RuntimePayloadMatches(root),"applied payload identity mismatch");
            Check(File.ReadAllText(Path.Combine(root,"VERSION")).Trim()==expected,"fallback or upgrade version mismatch");
            Check(File.ReadAllText(Path.Combine(root,"models","local-sentinel"))=="keep local model","version transition damaged local model fixture");
            Console.WriteLine("RELEASE_VERSION_TRANSITION_PASS "+expected);return;
        }
        if(args[0]=="archive"){
            string zip=args[1],oldZip=args[2],tampered=args[3],extra=args[4],root=args[5],fresh=args[6];
            Check(!MainForm.RuntimePayloadMatches(fresh),"missing runtime passed");
            Directory.CreateDirectory(root);File.WriteAllText(Path.Combine(root,"VERSION"),"0.7.6");File.WriteAllText(Path.Combine(root,"engine.py"),"old-engine");
            Directory.CreateDirectory(Path.Combine(root,"models"));File.WriteAllText(Path.Combine(root,"models","local-sentinel"),"keep local model");
            Reject(oldZip,root);Reject(tampered,root);Reject(extra,root);
            MainForm.ApplyVerifiedRuntimeArchive(zip,root);Check(MainForm.RuntimePayloadMatches(root),"upgraded runtime mismatch");Check(File.ReadAllText(Path.Combine(root,"models","local-sentinel"))=="keep local model","update damaged existing model files");
            MainForm.ApplyVerifiedRuntimeArchive(zip,fresh);Check(MainForm.RuntimePayloadMatches(fresh),"fresh runtime mismatch");
            File.AppendAllText(Path.Combine(fresh,"engine.py"),"\n# test tamper\n");Check(!MainForm.RuntimePayloadMatches(fresh),"tampering passed");MainForm.ApplyVerifiedRuntimeArchive(zip,fresh);Check(MainForm.RuntimePayloadMatches(fresh),"verified repair failed");
            Console.WriteLine("RELEASE_ARCHIVE_CONTRACT_PASS");return;
        }
        Application.EnableVisualStyles();Application.SetCompatibleTextRenderingDefault(false);
        using(var f=new QuietForm()){
            var handle=f.Handle;Set(f,"RuntimeRoot",args[1]);Set(f,"ReuseProfilePath",args[2]);Set(f,"AppBase",Path.GetDirectoryName(args[2]));
            Check((bool)Call(f,"RuntimeFilesCurrent"),"runtime mismatch");Check(Get<Button>(f,"installButton").Enabled,"normal install button disabled");
            if(args[0]=="setup"){
                Check(!(bool)Call(f,"IsEnvironmentReady"),"ready marker unexpectedly exists");
                var reuse=Call(f,"LoadReusableProfile",true,false);Check(reuse!=null,"existing model/Python profile validation failed");
                try { Call(f,"RunVerifyWithProfile",reuse); } catch { Console.Error.WriteLine(Get<TextBox>(f,"logBox").Text); throw; } Check((bool)Call(f,"IsEnvironmentReady"),"reuse verification did not mark ready");Console.WriteLine("RELEASE_REUSE_SETUP_PASS");return;
            }
            Check((bool)Call(f,"IsEnvironmentReady"),"runtime not prepared");
            Get<TextBox>(f,"inputBox").Text=args[3];Get<TextBox>(f,"outputBox").Text=args[4];Get<CheckBox>(f,"nextgenPreciseCheck").Checked=args[5]=="precise";
            var outs=new object[]{null,null,null};string cmd=(string)Call(f,"CaptureEngineArguments",outs);Check(cmd.Contains("--nextgen-precise")== (args[5]=="precise"),"incorrect actual launcher flag");
            if(args[0]=="run-click"){
                f.ShowInTaskbar=false;f.StartPosition=FormStartPosition.Manual;f.Location=new System.Drawing.Point(-12000,-12000);f.Show();f.Location=new System.Drawing.Point(-12000,-12000);Application.DoEvents();
                var run=Get<Button>(f,"runButton");int clicks=0;run.Click+=delegate{clicks++;};run.PerformClick();
                Check(clicks==1&&!run.Enabled&&!Get<Button>(f,"installButton").Enabled&&!Get<Button>(f,"checkButton").Enabled,"start click did not dispatch exactly once or did not disable conflicting controls");
                Check(Get<Control>(f,"busyLine").Visible&&run.Text=="\u5904\u7406\u4e2d\u2026","running UI missing real feedback");
                Check(Get<Label>(f,"jobStateLabel").Text=="\u6b63\u5728\u5904\u7406"&&Get<Label>(f,"jobNameLabel").Text==Path.GetFileName(args[3]),"actual job snapshot not started");
                var sw=System.Diagnostics.Stopwatch.StartNew();
                while(!run.Enabled && sw.ElapsedMilliseconds<120000){Application.DoEvents();System.Threading.Thread.Sleep(25);}
                Check(run.Enabled&&Get<Button>(f,"installButton").Enabled&&Get<Button>(f,"checkButton").Enabled,"run click did not return to idle");
                Check(!Get<TextBox>(f,"logBox").Text.Contains("[error]"),"actual run click failed");
                Check(!Get<Control>(f,"busyLine").Visible&&run.Text=="\u5f00\u59cb\u5904\u7406","idle feedback did not reset");
                Check(Get<Label>(f,"jobHeading").Text=="\u4e0a\u6b21\u4efb\u52a1"&&Get<Label>(f,"jobStateLabel").Text=="\u5904\u7406\u7ed3\u675f"&&!Get<System.Windows.Forms.Timer>(f,"jobTimer").Enabled,"actual job summary not frozen");
                Console.WriteLine("ACTUAL_START_BUTTON_CLICK_PASS");
            }else{
                Call(f,"RunEngine",cmd,args[4],(string)outs[0],(string)outs[1],(string)outs[2]);Application.DoEvents();
            }Check(Directory.GetFiles(args[4],"*_nextgen_report.json",SearchOption.AllDirectories).Length==1,"actual engine report absent");Console.WriteLine("RELEASE_LAUNCHER_E2E_PASS");
        }
    }
}
