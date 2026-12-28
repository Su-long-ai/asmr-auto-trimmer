using System;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Imaging;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Threading;
using System.Windows.Forms;
using ASMRAutoTrimmer;

// Actual native controls and message pump, with no desktop cursor movement
// or interaction with the installed app. Engine actions are not invoked.
public static class LauncherMotionContract
{
    sealed class QuietForm:MainForm
    {
        protected override bool ShowWithoutActivation { get { return true; } }
    }
    static void Check(bool b,string s) {if(!b)throw new Exception(s);}
    static T MainField<T>(MainForm f,string n){return (T)typeof(MainForm).GetField(n,BindingFlags.Instance|BindingFlags.NonPublic).GetValue(f);}
    static T State<T>(Button b,string n){return (T)b.GetType().GetField(n,BindingFlags.Instance|BindingFlags.NonPublic).GetValue(b);}
    static bool TimerEnabled(Control c,string name){var timer=c.GetType().GetField(name,BindingFlags.Instance|BindingFlags.NonPublic).GetValue(c);return (bool)timer.GetType().GetProperty("Enabled").GetValue(timer,null);}
    static void Fire(Button b,string name,EventArgs a){b.GetType().GetMethod(name,BindingFlags.Instance|BindingFlags.NonPublic).Invoke(b,new object[]{a});}
    static void Call(MainForm f,string name,params object[] args){typeof(MainForm).GetMethod(name,BindingFlags.Instance|BindingFlags.NonPublic).Invoke(f,args);}
    static void Pump(int ms){var watch=Stopwatch.StartNew();while(watch.ElapsedMilliseconds<ms){Application.DoEvents();Thread.Sleep(5);}Application.DoEvents();}
    [DllImport("user32.dll", SetLastError=true)]static extern bool PrintWindow(IntPtr hwnd,IntPtr dc,uint flags);
    static void Save(MainForm f,string path)
    {
        if(path==null)return;
        f.Update();Application.DoEvents();
        using(var bitmap=new Bitmap(f.Width,f.Height))
        {
            bool ok;
            using(var g=Graphics.FromImage(bitmap))
            {var dc=g.GetHdc();try{ok=PrintWindow(f.Handle,dc,2);}finally{g.ReleaseHdc(dc);}}
            if(!ok)throw new Exception("PrintWindow failed");
            bitmap.Save(path,ImageFormat.Png);
        }
    }
    static void Frame(MainForm f,Button b,string dest,string file)
    {
        Console.WriteLine(file+" hover="+State<float>(b,"hover").ToString("F3")+" press="+State<float>(b,"press").ToString("F3"));
        if(dest!=null)Save(f,Path.Combine(dest,file+".png"));
    }
    [STAThread]
    public static void Main(string[] args)
    {
        Application.EnableVisualStyles();Application.SetCompatibleTextRenderingDefault(false);
        string dest=args.Length==0?null:args[0];
        bool enabled=SystemInformation.IsMenuAnimationEnabled&&!SystemInformation.HighContrast;
        Console.WriteLine("SYSTEM_ANIMATION_ENABLED "+enabled);
        using(var f=new QuietForm())
        {
            f.ShowInTaskbar=false;f.StartPosition=FormStartPosition.Manual;
            f.Location=new Point(-12000,-12000); f.Show();f.Location=new Point(-12000,-12000);
            Pump(150);
            MainField<TextBox>(f,"inputBox").Text=@"C:\Audio\Sample";
            MainField<TextBox>(f,"outputBox").Text=@"C:\Audio\Sample\_ASMR_processed";
            MainField<TextBox>(f,"logBox").Text="[check] Runtime ready.\r\n[check] NVIDIA CUDA: OK.\r\n";
            Call(f,"SetGpu",true);Call(f,"SetStatus","\u73af\u5883\u5c31\u7eea");
            var b=MainField<Button>(f,"runButton");
            Rectangle hit=b.Bounds;
            int clicks=0;b.Click+=delegate{clicks++;};
            var center=new MouseEventArgs(MouseButtons.Left,1,b.Width/2,b.Height/2,0);
            Frame(f,b,dest,"motion-00-idle");
            Fire(b,"OnMouseEnter",EventArgs.Empty);
            Check(!enabled||TimerEnabled(b,"animation"),"hover timer did not start");
            Pump(38);Frame(f,b,dest,"motion-01-enter");
            Pump(130);Frame(f,b,dest,"motion-02-hover");
            Check(State<float>(b,"hover")>.99f&&!TimerEnabled(b,"animation"),"hover did not settle");
            Fire(b,"OnMouseDown",center);
            Pump(35);Frame(f,b,dest,"motion-03-pressing");
            Pump(130);Frame(f,b,dest,"motion-04-pressed");
            Check(State<float>(b,"press")>.99f,"press did not settle");
            Check(b.Bounds==hit,"animation changed native hitbox");
            // Simulate a release outside the button, so its actual processing
            // handler cannot fire during the visual motion audit.
            Fire(b,"OnMouseLeave",EventArgs.Empty);
            Fire(b,"OnMouseUp",new MouseEventArgs(MouseButtons.Left,1,-20,-20,0));
            Pump(35);Frame(f,b,dest,"motion-05-release");
            Pump(130);Frame(f,b,dest,"motion-06-idle");
            Check(State<float>(b,"press")<.001f&&State<float>(b,"hover")<.001f&&!TimerEnabled(b,"animation"),"release left animation running");
            Check(clicks==0,"outside release unexpectedly invoked processing");
            var precise=MainField<CheckBox>(f,"nextgenPreciseCheck");
            var checkType=precise.GetType();
            var pos=checkType.GetField("switchPosition",BindingFlags.Instance|BindingFlags.NonPublic);
            var timer=checkType.GetField("switchTimer",BindingFlags.Instance|BindingFlags.NonPublic);
            var click=checkType.GetMethod("OnClick",BindingFlags.Instance|BindingFlags.NonPublic);
            Check(!precise.Checked&&(float)pos.GetValue(precise)==0f,"initial switch");
            click.Invoke(precise,new object[]{EventArgs.Empty});
            Check(precise.Checked,"native checkbox click did not enable precise");
            Pump(35);Console.WriteLine("switch-on-mid "+ ((float)pos.GetValue(precise)).ToString("F3"));
            if(dest!=null)Save(f,Path.Combine(dest,"switch-01-mid.png"));
            Pump(140);Check((float)pos.GetValue(precise)>.99f&&!TimerEnabled(precise,"switchTimer"),"switch did not settle");
            if(dest!=null)Save(f,Path.Combine(dest,"switch-02-on.png"));
            click.Invoke(precise,new object[]{EventArgs.Empty});Check(!precise.Checked,"second click did not disable");
            Pump(140);Check((float)pos.GetValue(precise)<.001f,"switch did not reset");
            if(dest!=null)Save(f,Path.Combine(dest,"switch-03-off.png"));
            click.Invoke(precise,new object[]{EventArgs.Empty});
            MainField<ComboBox>(f,"processingModeBox").SelectedIndex=1;Pump(20);
            Check(!precise.Enabled&&!precise.Checked&&(float)pos.GetValue(precise)==0f&&!TimerEnabled(precise,"switchTimer"),"non-NextGen switch animation not cleared");
            MainField<ComboBox>(f,"processingModeBox").SelectedIndex=0;
            // Keyboard and programmatic/native clicks tested on harmless
            // cancellation of a simulated install state (no process exists).
            var c=MainField<Button>(f,"cancelButton");
            Call(f,"SetInstallUi",true,false);Check(MainField<Control>(f,"busyLine").Visible,"install busy indicator not shown");
            int cancellationClicks=0;c.Click+=delegate{cancellationClicks++;};
            Fire(c,"OnKeyDown",new KeyEventArgs(Keys.Space));Pump(150);
            Check(State<float>(c,"press")>.99f,"keyboard press did not animate");
            Fire(c,"OnKeyUp",new KeyEventArgs(Keys.Space));Pump(150);
            Check(State<float>(c,"press")<.001f,"keyboard release did not settle");
            int before=cancellationClicks;c.PerformClick();Pump(20);
            Check(cancellationClicks==before+1,"native PerformClick did not dispatch exactly once");
            Fire(c,"OnMouseEnter",EventArgs.Empty);Fire(c,"OnMouseDown",new MouseEventArgs(MouseButtons.Left,1,5,5,0));Pump(40);
            c.Enabled=false;Pump(20);
            Check(State<float>(c,"press")==0f&&State<float>(c,"hover")==0f&&!TimerEnabled(c,"animation"),"disabled button animated");
            before=cancellationClicks;c.PerformClick();Pump(20);
            Check(cancellationClicks==before,"disabled click dispatched");
            Check(b.Bounds==hit,"hitbox changed after other animation");
            Console.WriteLine("NATIVE_MOTION_CONTRACT_PASS");
        }
    }
}