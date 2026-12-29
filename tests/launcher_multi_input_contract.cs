using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Drawing;
using System.Windows.Forms;
using ASMRAutoTrimmer;
public static class LauncherMultiInputContract
{
    sealed class QuietForm:MainForm{protected override bool ShowWithoutActivation{get{return true;}}}
    [DllImport("shell32.dll",CharSet=CharSet.Unicode)]static extern IntPtr CommandLineToArgvW(string command,out int argc);
    [DllImport("kernel32.dll")]static extern IntPtr LocalFree(IntPtr p);
    [DllImport("user32.dll")]static extern bool PrintWindow(IntPtr hwnd,IntPtr dc,uint flags);
    static void Capture(MainForm f,string path){Pump();using(var bmp=new Bitmap(f.Width,f.Height))using(var g=Graphics.FromImage(bmp)){var dc=g.GetHdc();try{Check(PrintWindow(f.Handle,dc,2),"PrintWindow failed");}finally{g.ReleaseHdc(dc);}bmp.Save(path,System.Drawing.Imaging.ImageFormat.Png);}}
    static T Field<T>(MainForm f,string n){return (T)typeof(MainForm).GetField(n,BindingFlags.Instance|BindingFlags.NonPublic).GetValue(f);}
    static object Call(MainForm f,string n,params object[] args){return typeof(MainForm).GetMethod(n,BindingFlags.Instance|BindingFlags.NonPublic|BindingFlags.Static).Invoke(f,args);}
    static void Check(bool b,string why){if(!b)throw new Exception(why);}
    static void Pump(){Application.DoEvents();}
    static void Show(QuietForm f){f.ShowInTaskbar=false;f.StartPosition=FormStartPosition.Manual;f.Location=new Point(-12000,-12000);f.Show();f.Location=new Point(-12000,-12000);Pump();}
    static string[] Paths(MainForm f){return (string[])Call(f,"CurrentInputPaths");}
    static string[] Parse(string s)
    {
        int n;var p=CommandLineToArgvW(s,out n);Check(p!=IntPtr.Zero,"argv");
        try{var a=new string[n];for(int i=0;i<n;i++)a[i]=Marshal.PtrToStringUni(Marshal.ReadIntPtr(p,i*IntPtr.Size));return a;}finally{LocalFree(p);}
    }
    static void Fire(Control c,string method,DragEventArgs e){typeof(Control).GetMethod(method,BindingFlags.Instance|BindingFlags.NonPublic).Invoke(c,new object[]{e});}
    static DragEventArgs Event(params string[] paths){var data=new DataObject();data.SetData(DataFormats.FileDrop,paths);return new DragEventArgs(data,0,0,0,DragDropEffects.Copy,DragDropEffects.None);}
    static void Drop(Control c,params string[] paths){var e=Event(paths);Fire(c,"OnDragEnter",e);Check(e.Effect==DragDropEffects.Copy,"drop rejected "+c.GetType().Name);Fire(c,"OnDragDrop",e);Check(e.Effect==DragDropEffects.Copy,"drop did not commit");Pump();}
    static void Traverse(Control c,List<Control> all){all.Add(c);foreach(Control child in c.Controls)Traverse(child,all);}
    static void Set(MainForm f,string n,object value){typeof(MainForm).GetField(n,BindingFlags.Instance|BindingFlags.NonPublic).SetValue(f,value);}
    [STAThread]public static void Main(string[] args)
    {
        Application.EnableVisualStyles();Application.SetCompatibleTextRenderingDefault(false);
        using(var f=new QuietForm())
        {
            if(args[0]=="run")
            {
                Set(f,"RuntimeRoot",args[1]);Set(f,"ReuseProfilePath",args[2]);Set(f,"AppBase",Path.GetDirectoryName(args[2]));
                Check((bool)Call(f,"IsEnvironmentReady"),"preview runtime not ready");
                var selected=new List<string>();for(int i=4;i<args.Length;i++)selected.Add(args[i]);
                Show(f);
                Check((bool)Call(f,"ApplySelectedInputs",(object)selected.ToArray()),"real inputs invalid");
                Field<TextBox>(f,"outputBox").Text=args[3];
                Field<ComboBox>(f,"outputModeBox").SelectedIndex=2; // both tracks and merged
                var run=Field<Button>(f,"runButton");run.PerformClick();Check(!run.Enabled,"start did not dispatch");
                Check(Field<Label>(f,"jobNameLabel").Text==selected.Count+" 条音频","running snapshot count");
                var clock=System.Diagnostics.Stopwatch.StartNew();
                while(!run.Enabled&&clock.ElapsedMilliseconds<180000){Application.DoEvents();System.Threading.Thread.Sleep(20);}
                Check(run.Enabled&&!Field<System.Text.StringBuilder>(f,"rawLog").ToString().Contains("[error]"),"real multi-file launcher run failed");
                Check(File.Exists(Path.Combine(args[3],"batch_summary_nextgen.csv")),"actual batch report missing");
                var log=Field<TextBox>(f,"logBox");var raw=Field<System.Text.StringBuilder>(f,"rawLog");
                var concise=Field<System.Text.StringBuilder>(f,"simpleLog");var detail=Field<Button>(f,"logDetailButton");
                Check(log.Text==concise.ToString()&&log.Text.Contains("成功 2 条")&&log.Text.Contains("全部处理完成")&&!log.Text.Contains("[summary]"),"real concise log invalid");
                File.WriteAllText(Path.Combine(args[3],"simple-log.txt"),log.Text);Capture(f,Path.Combine(Path.GetDirectoryName(args[3]),"actual-simple.png"));
                detail.PerformClick();Pump();Check(log.Text==raw.ToString()&&log.Text.Contains("[summary] ok=2 rejected=0 failed=0"),"complete actual detailed log lost");
                File.WriteAllText(Path.Combine(args[3],"raw-log.txt"),log.Text);Capture(f,Path.Combine(Path.GetDirectoryName(args[3]),"actual-detailed.png"));
                detail.PerformClick();Pump();Check(log.Text==concise.ToString(),"actual log collapse failed");
                Console.WriteLine("ACTUAL_MULTI_LAUNCHER_RUN_PASS");return;
            }
            string dir=args[1];Directory.CreateDirectory(dir);
            string folder=Path.Combine(dir,"other");Directory.CreateDirectory(folder);
            string a=Path.Combine(dir,"测试 一.wav"),b=Path.Combine(folder,"测试 二.mp3"),c=Path.Combine(dir,"unselected.flac"),bad=Path.Combine(dir,"not-audio.txt");
            foreach(var p in new[]{a,b,c,bad})File.WriteAllText(p,"fixture");
            Show(f);
            using(var picker=(OpenFileDialog)Call(f,"CreateInputPicker")){Check(picker.Multiselect&&picker.CheckFileExists&&picker.CheckPathExists,"native picker not multiselect");}
            var all=new List<Control>();Traverse(f,all);
            Check(all.TrueForAll(x=>x.AllowDrop),"some visible area is not drop enabled");
            Check(all.FindAll(x=>x is Button&&x.Text=="选择音频").Count==1&&!all.Exists(x=>x is Button&&x.Text=="选择专辑"),"old separate picker remains");
            var input=Field<TextBox>(f,"inputBox");var output=Field<TextBox>(f,"outputBox");
            var hovered=Event(a,b);var old=input.Text;
            Fire(Field<TextBox>(f,"logBox"),"OnDragEnter",hovered);
            Check(hovered.Effect==DragDropEffects.Copy&&input.Text==old,"drag enter must not commit before release");
            Fire(Field<TextBox>(f,"logBox"),"OnDragLeave",hovered);Check(input.Text==old,"drag leave must not commit");
            // Drop on four different native areas (not only the original input).
            Drop(Field<TextBox>(f,"logBox"),a,b,a);
            Check(Paths(f).Length==2&&Paths(f)[0]==a&&Paths(f)[1]==b,"selection was broadened or dedup missing");
            Check(Field<Label>(f,"jobNameLabel").Text=="2 条音频","draft count not shown");
            Capture(f,Path.Combine(Path.GetDirectoryName(dir),"multi-selection.png"));
            Check(output.Text==Path.Combine(dir,"_ASMR_processed"),"default output wrong");
            var parsed=Parse((string)Call(f,"CaptureEngineArguments",new object[]{null,null,null}));
            int first=Array.IndexOf(parsed,"--input");
            Check(first>0&&parsed[first+1]==a&&parsed[first+2]=="--input"&&parsed[first+3]==b&&Array.IndexOf(parsed,c)<0,"exact Windows command args");
            Drop(Field<Button>(f,"themeButton"),b);
            Check(Paths(f).Length==1&&Paths(f)[0]==b&&output.Text==Path.Combine(folder,"_ASMR_processed"),"automatic output did not follow new selection");
            output.Text=Path.Combine(dir,"custom");
            Drop(Field<Button>(f,"runButton"),b,a);
            Check(output.Text==Path.Combine(dir,"custom"),"custom output overwritten");
            var invalid=Event(a,bad);Fire(f,"OnDragEnter",invalid);Fire(f,"OnDragDrop",invalid);
            Check(invalid.Effect==DragDropEffects.None&&Paths(f).Length==2,"mixed-invalid drop changed selection");
            Drop(f,folder);Check(Paths(f).Length==1&&Paths(f)[0]==folder,"single folder drag compatibility");
            Drop(Field<ComboBox>(f,"outputModeBox"),a,b);
            input.Text=c;Check(Paths(f).Length==1&&Paths(f)[0]==c,"manual path retained stale multi-list");
            // Verify that a long captured selection switches to a local UTF-8 list,
            // not a truncated native command, even with Chinese and spaces.
            var longPaths=new string[350];for(int i=0;i<longPaths.Length;i++)longPaths[i]=Path.Combine(dir,new String('a',100)+i+" 中文.wav");
            var outArgs=new object[]{longPaths,null,null,null,null};
            var command=(string)Call(f,"PrepareInputArguments",outArgs);var manifest=(string)outArgs[1];
            try{Check(manifest!=null&&Array.IndexOf(Parse(command),"--input-list")>0,"long selection did not use manifest");Check(String.Join("|",File.ReadAllLines(manifest))==String.Join("|",longPaths),"manifest lost/reordered paths");}finally{if(manifest!=null)File.Delete(manifest);}
            Console.WriteLine("MULTI_INPUT_NATIVE_CONTRACT_PASS targets="+all.Count);
        }
    }
}
