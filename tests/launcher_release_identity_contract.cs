using System;
using System.IO;
using System.Reflection;
using System.Windows.Forms;
using ASMRAutoTrimmer;
public static class ReleaseIdentityContract
{
    static void Check(bool b,string m){if(!b)throw new Exception(m);}
    static void Set(MainForm f,string n,object value){typeof(MainForm).GetField(n,BindingFlags.Instance|BindingFlags.NonPublic).SetValue(f,value);}
    static T Get<T>(MainForm f,string n){return (T)typeof(MainForm).GetField(n,BindingFlags.Instance|BindingFlags.NonPublic).GetValue(f);}
    static object Call(MainForm f,string n,params object[] args){return typeof(MainForm).GetMethod(n,BindingFlags.Instance|BindingFlags.NonPublic).Invoke(f,args);}
    static void Reject(string archive,string root){bool rejected=false;try{MainForm.ApplyVerifiedRuntimeArchive(archive,root);}catch(InvalidDataException){rejected=true;}Check(rejected,"invalid archive accepted");Check(File.ReadAllText(Path.Combine(root,"VERSION"))=="0.7.5","invalid archive wrote into old runtime");Check(File.ReadAllText(Path.Combine(root,"engine.py"))=="old-engine","invalid archive changed old runtime engine");}
    [STAThread]
    public static void Main(string[] args)
    {
        if(args[0]=="archive"){
            string zip=args[1],oldZip=args[2],tampered=args[3],extra=args[4],root=args[5],fresh=args[6];
            Check(!MainForm.RuntimePayloadMatches(fresh),"missing runtime passed");
            Directory.CreateDirectory(root);File.WriteAllText(Path.Combine(root,"VERSION"),"0.7.5");File.WriteAllText(Path.Combine(root,"engine.py"),"old-engine");
            Directory.CreateDirectory(Path.Combine(root,"models"));File.WriteAllText(Path.Combine(root,"models","local-sentinel"),"keep local model");
            Reject(oldZip,root);Reject(tampered,root);Reject(extra,root);
            MainForm.ApplyVerifiedRuntimeArchive(zip,root);Check(MainForm.RuntimePayloadMatches(root),"upgraded runtime mismatch");Check(File.ReadAllText(Path.Combine(root,"models","local-sentinel"))=="keep local model","update damaged existing model files");
            MainForm.ApplyVerifiedRuntimeArchive(zip,fresh);Check(MainForm.RuntimePayloadMatches(fresh),"fresh runtime mismatch");
            File.AppendAllText(Path.Combine(fresh,"engine.py"),"\n# test tamper\n");Check(!MainForm.RuntimePayloadMatches(fresh),"tampering passed");MainForm.ApplyVerifiedRuntimeArchive(zip,fresh);Check(MainForm.RuntimePayloadMatches(fresh),"verified repair failed");
            Console.WriteLine("RELEASE_ARCHIVE_CONTRACT_PASS");return;
        }
        using(var f=new MainForm()){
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
            Call(f,"RunEngine",cmd,args[4],(string)outs[0],(string)outs[1],(string)outs[2]);Application.DoEvents();Check(Directory.GetFiles(args[4],"*_nextgen_report.json",SearchOption.AllDirectories).Length==1,"actual engine report absent");Console.WriteLine("RELEASE_LAUNCHER_E2E_PASS");
        }
    }
}
