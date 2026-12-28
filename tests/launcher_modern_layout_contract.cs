using System;
using System.Collections.Generic;
using System.Drawing;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Windows.Forms;
using ASMRAutoTrimmer;
public static class UiPreviewContract
{
    sealed class QuietForm:MainForm { protected override bool ShowWithoutActivation { get { return true; } } }

    static T Field<T>(MainForm f,string n){return (T)typeof(MainForm).GetField(n,BindingFlags.Instance|BindingFlags.NonPublic).GetValue(f);}
    static object Call(MainForm f,string n,params object[] a){return typeof(MainForm).GetMethod(n,BindingFlags.Instance|BindingFlags.NonPublic).Invoke(f,a);}
    static void Force(Control c){var handle=c.Handle;foreach(Control v in c.Controls)Force(v);c.PerformLayout();}
    static void Check(bool b,string s){if(!b)throw new Exception(s);}
    static void BoundsCheck(MainForm f,string context){
        var fields=new string[]{"inputBox","outputBox","outputModeBox","processingModeBox","outputFormatBox","gpuCheck","nextgenPreciseCheck","checkButton","installButton","pauseButton","cancelButton","runButton","openButton","status","logBox","themeButton","jobHeading","jobStateLabel","jobNameLabel","jobTimeLabel","jobOptionsLabel","jobDestinationLabel","busyLine"};
        var bounds=new List<Rectangle>();var visibleNames=new List<string>();
        foreach(var n in fields){var c=Field<Control>(f,n);if(!c.Visible){Console.WriteLine(context+" hidden "+n);continue;}visibleNames.Add(n);var rect=c.Parent.ClientRectangle;Check(rect.Contains(c.Bounds),context+" OUTSIDE: "+n+" "+c.Bounds+" parent="+rect);Check(c.Width>10&&c.Height>10,context+" zero-size "+n);var r=f.RectangleToClient(c.Parent.RectangleToScreen(c.Bounds));bounds.Add(r);Console.WriteLine(context+" "+n+" "+r);}
        for(int i=0;i<bounds.Count;i++)for(int j=i+1;j<bounds.Count;j++){var cross=Rectangle.Intersect(bounds[i],bounds[j]);Check(cross.Width<1||cross.Height<1,context+" overlap "+visibleNames[i]+"/"+visibleNames[j]+" "+cross);}
    }
    static SplitContainer FindSplit(Control c){ if(c is SplitContainer)return (SplitContainer)c;foreach(Control v in c.Controls){var s=FindSplit(v);if(s!=null)return s;}return null;}
    [DllImport("user32.dll", SetLastError=true)] static extern bool PrintWindow(IntPtr hWnd, IntPtr hdc, uint flags);
    static void Save(MainForm f,string path){Force(f);f.Update();Application.DoEvents();using(var b=new Bitmap(f.Width,f.Height)){bool ok;using(var g=Graphics.FromImage(b)){IntPtr dc=g.GetHdc();try{ok=PrintWindow(f.Handle,dc,2);}finally{g.ReleaseHdc(dc);}}if(!ok)f.DrawToBitmap(b,new Rectangle(0,0,b.Width,b.Height));b.Save(path,System.Drawing.Imaging.ImageFormat.Png);}Console.WriteLine("CAPTURE "+path+" "+f.Width+"x"+f.Height);}
    static void Fixture(MainForm f,bool populated){
        Field<TextBox>(f,"logBox").Text="[启动] ASMR Auto Trimmer · 本地工作空间\r\n[提示] “检查环境”只读取本机状态，不联网、不安装。\r\n[提示] 已有兼容 Python 和模型时优先复用；源音频不会上传。\r\n[NextGen] 默认寻找连续好段，支持 FLAC / WAV / M4A / MP3。\r\n";
        if(populated){Field<TextBox>(f,"inputBox").Text=@"C:\Audio\试听专辑";Field<TextBox>(f,"outputBox").Text=@"C:\Audio\试听专辑\_ASMR_processed";Field<TextBox>(f,"logBox").AppendText("[check] NVIDIA CUDA: OK\r\n[check] FFmpeg / ffprobe: OK\r\n[check] 兼容环境可复用；运行时版本匹配。\r\n");Call(f,"SetGpu",true);Call(f,"SetStatus","环境就绪");}
    }
    [STAThread]public static void Main(string[] args){
        Application.EnableVisualStyles();Application.SetCompatibleTextRenderingDefault(false);
        using(var f=new QuietForm()){
            f.ShowInTaskbar=false;f.StartPosition=FormStartPosition.Manual;f.Location=new Point(-12000,-12000);f.Show();f.Location=new Point(-12000,-12000);Force(f);Fixture(f,args[0]=="old");
            if(args[0]=="old"){Save(f,args[1]+"\\baseline.png");return;}
            BoundsCheck(f,"default");Save(f,args[1]+"\\01-default.png");
            Fixture(f,true);Force(f);BoundsCheck(f,"ready");Save(f,args[1]+"\\02-ready.png");
            var nativeLog=Field<TextBox>(f,"logBox");var lt=nativeLog.GetType();
            var first=lt.GetProperty("FirstVisibleLine");var lastFirst=lt.GetProperty("LastFirstLine");
            var scrollTo=lt.GetMethod("ScrollToLine");var scrollWheel=lt.GetMethod("ScrollWheel");
            string originalLog=nativeLog.Text;var sample=new System.Text.StringBuilder();
            for(int line=0;line<110;line++)sample.AppendLine(String.Format("[fixture {0:000}] Audio processing activity. This line is intentionally long to test wrapping and scrolling in a real native edit control.",line));
            nativeLog.Text=sample.ToString();nativeLog.SelectionStart=nativeLog.TextLength;nativeLog.ScrollToCaret();Application.DoEvents();
            Check((int)lastFirst.GetValue(nativeLog,null)>0&&(int)first.GetValue(nativeLog,null)>0,"overflow did not scroll to recent native lines");
            scrollTo.Invoke(nativeLog,new object[]{0});Application.DoEvents();Check((int)first.GetValue(nativeLog,null)==0,"scroll to beginning failed");
            scrollWheel.Invoke(nativeLog,new object[]{-120});Application.DoEvents();
            if(SystemInformation.MouseWheelScrollLines!=0)Check((int)first.GetValue(nativeLog,null)>0,"native wheel scrolling failed");
            scrollTo.Invoke(nativeLog,new object[]{(int)lastFirst.GetValue(nativeLog,null)});Application.DoEvents();
            Check((int)first.GetValue(nativeLog,null)>0&&nativeLog.Text==sample.ToString(),"scroll modified log or failed to reach end");
            Save(f,args[1]+"\\10-overflow-log-fixture.png");
            nativeLog.Text=originalLog;nativeLog.SelectionStart=nativeLog.TextLength;nativeLog.ScrollToCaret();
            string kept=nativeLog.Text;nativeLog.Text=sample.ToString();Application.DoEvents();
            Control bar=null;foreach(Control child in nativeLog.Parent.Controls)if(child.GetType().Name=="LogScrollBar")bar=child;
            Check(bar!=null,"custom log scrollbar missing");
            var move=bar.GetType().GetMethod("MoveThumb",BindingFlags.Instance|BindingFlags.NonPublic);
            move.Invoke(bar,new object[]{(float)bar.Height});Application.DoEvents();Check((int)first.GetValue(nativeLog,null)>0,"scrollbar thumb to end failed");
            move.Invoke(bar,new object[]{0f});Application.DoEvents();Check((int)first.GetValue(nativeLog,null)==0,"scrollbar thumb to beginning failed");
            nativeLog.Text=kept;
            Console.WriteLine("NATIVE_LOG_SCROLL_CONTRACT_PASS");
            var theme=Field<Button>(f,"themeButton");
            var argsBefore=(string)Call(f,"CaptureEngineArguments",new object[]{null,null,null});
            var source=Field<TextBox>(f,"inputBox").Text;
            theme.PerformClick();Force(f);Check(f.BackColor.R>240,"light palette not applied");BoundsCheck(f,"light-ready");Save(f,args[1]+"\\08-light-ready.png");
            Check((string)Call(f,"CaptureEngineArguments",new object[]{null,null,null})==argsBefore&&Field<TextBox>(f,"inputBox").Text==source,"appearance changed command or source");
            theme.PerformClick();Force(f);Check(f.BackColor.R<40,"dark palette not restored");Check((string)Call(f,"CaptureEngineArguments",new object[]{null,null,null})==argsBefore,"dark restore changed command");
            var combo=Field<ComboBox>(f,"processingModeBox");Control face=null;
            foreach(Control child in combo.Parent.Controls)if(child.GetType().Name=="ComboChevron")face=child;
            Check(face!=null&&face.Visible,"custom combo face missing");
            int openings=0;combo.DropDown+=delegate{openings++;};
            try{
                face.GetType().GetMethod("OnClick",BindingFlags.Instance|BindingFlags.NonPublic).Invoke(face,new object[]{EventArgs.Empty});
                Check(openings==1&&combo.DroppedDown,"custom face did not open actual native dropdown");
            }finally{combo.DroppedDown=false;}
            Check(!combo.DroppedDown,"native dropdown did not close");
            Console.WriteLine("NATIVE_COMBO_FACE_CONTRACT_PASS");
            Save(f,args[1]+"\\11-dark-restored.png");
            Call(f,"BeginJobPresentation");Field<Button>(f,"runButton").Enabled=false;Call(f,"SetStatus","\u6b63\u5728\u5904\u7406...");
            Field<TextBox>(f,"inputBox").Text=@"C:\Audio\next.wav";
            Check(Field<Label>(f,"jobNameLabel").Text!= "next.wav","active job summary follows edited next source");
            var elapsed=System.Diagnostics.Stopwatch.StartNew();
            while(elapsed.ElapsedMilliseconds<1150){Application.DoEvents();System.Threading.Thread.Sleep(30);}
            Check(Field<Label>(f,"jobTimeLabel").Text!="00:00","live task clock did not advance");
            Force(f);BoundsCheck(f,"running-summary");Save(f,args[1]+"\\09-running-summary-fixture.png");
            Call(f,"EndJobPresentation",true);Field<Button>(f,"runButton").Enabled=true;Call(f,"SetStatus","\u5b8c\u6210");
            Check(Field<Label>(f,"jobHeading").Text=="\u4e0a\u6b21\u4efb\u52a1","last job summary was not frozen");
            Fixture(f,true);
            Field<CheckBox>(f,"nextgenPreciseCheck").Checked=true;Field<ComboBox>(f,"processingModeBox").SelectedIndex=1;Check(!Field<CheckBox>(f,"nextgenPreciseCheck").Checked&&!Field<CheckBox>(f,"nextgenPreciseCheck").Enabled,"Precise was not disabled outside NextGen");
            f.Size=f.MinimumSize;Force(f);BoundsCheck(f,"minimum");Save(f,args[1]+"\\03-minimum-standard.png");
            Field<ComboBox>(f,"processingModeBox").SelectedIndex=0;Check(Field<CheckBox>(f,"nextgenPreciseCheck").Enabled,"Precise not re-enabled");
            var split=FindSplit(f);Check(split!=null,"split pane absent");
            split.SplitterDistance=split.Panel1MinSize;Force(f);BoundsCheck(f,"narrow-inspector");Save(f,args[1]+"\\04-minimum-narrow-inspector.png");
            split.SplitterDistance=split.ClientSize.Width-split.SplitterWidth-split.Panel2MinSize;Force(f);BoundsCheck(f,"narrow-activity");Save(f,args[1]+"\\07-minimum-narrow-activity.png");
            float u=(float)typeof(MainForm).GetField("UiScale",BindingFlags.Static|BindingFlags.NonPublic).GetValue(null);f.ClientSize=new Size((int)Math.Round(1250*u),(int)Math.Round(770*u));split.SplitterDistance=(int)Math.Round(480*u);Force(f);BoundsCheck(f,"wider-workspace");Save(f,args[1]+"\\05-wide.png");
            Check(Field<Button>(f,"checkButton").Visible&&Field<Button>(f,"installButton").Visible&&!Field<Button>(f,"pauseButton").Visible&&!Field<Button>(f,"cancelButton").Visible,"idle machine controls wrong");
            Call(f,"SetInstallUi",true,false);
            Check(!Field<Button>(f,"runButton").Enabled&&!Field<Button>(f,"installButton").Enabled&&Field<Button>(f,"pauseButton").Enabled&&Field<Button>(f,"cancelButton").Enabled,"install-running buttons incorrect");
            Check(!Field<Button>(f,"checkButton").Visible&&!Field<Button>(f,"installButton").Visible&&Field<Button>(f,"pauseButton").Visible&&Field<Button>(f,"cancelButton").Visible,"running machine controls wrong");
            Call(f,"SetStatus","\u5b89\u88c5\u4e2d...");Force(f);BoundsCheck(f,"install");Save(f,args[1]+"\\06-install-running.png");
            Call(f,"SetInstallUi",false,true);Check(Field<Button>(f,"installButton").Enabled&&Field<Button>(f,"runButton").Enabled&&!Field<Button>(f,"pauseButton").Enabled&&Field<Button>(f,"cancelButton").Enabled==false,"paused state buttons incorrect");
            Check(Field<Button>(f,"checkButton").Visible&&Field<Button>(f,"installButton").Visible&&!Field<Button>(f,"pauseButton").Visible&&!Field<Button>(f,"cancelButton").Visible,"paused/idle visibility wrong");
            var dropRoot=System.IO.Path.Combine(args[1],"drop-contract-fixture");
            System.IO.Directory.CreateDirectory(dropRoot);
            var audio=System.IO.Path.Combine(dropRoot,"sample.wav");var notAudio=System.IO.Path.Combine(dropRoot,"sample.txt");
            System.IO.File.WriteAllText(audio,"fixture");System.IO.File.WriteAllText(notAudio,"fixture");
            var data=new DataObject();data.SetData(DataFormats.FileDrop,new string[]{audio});
            var input=Field<TextBox>(f,"inputBox");var output=Field<TextBox>(f,"outputBox");
            output.Text="";var ev=new DragEventArgs(data,0,0,0,DragDropEffects.Copy,DragDropEffects.None);
            typeof(Control).GetMethod("OnDragEnter",BindingFlags.Instance|BindingFlags.NonPublic).Invoke(input,new object[]{ev});
            Check(ev.Effect==DragDropEffects.Copy,"single audio not accepted");
            typeof(Control).GetMethod("OnDragDrop",BindingFlags.Instance|BindingFlags.NonPublic).Invoke(input,new object[]{ev});
            Check(input.Text==audio&&output.Text==System.IO.Path.Combine(dropRoot,"_ASMR_processed"),"drag input did not preserve source picker semantics");
            output.Text=@"C:\Audio\custom";
            var folder=new DataObject();folder.SetData(DataFormats.FileDrop,new string[]{dropRoot});
            typeof(Control).GetMethod("OnDragDrop",BindingFlags.Instance|BindingFlags.NonPublic).Invoke(input,new object[]{new DragEventArgs(folder,0,0,0,DragDropEffects.Copy,DragDropEffects.Copy)});
            Check(input.Text==dropRoot&&output.Text==@"C:\Audio\custom","folder drop overwrote custom output");
            foreach(string[] paths in new[]{new[]{audio,notAudio},new[]{notAudio}}){
                var invalid=new DataObject();invalid.SetData(DataFormats.FileDrop,paths);
                var reject=new DragEventArgs(invalid,0,0,0,DragDropEffects.Copy,DragDropEffects.Copy);
                typeof(Control).GetMethod("OnDragEnter",BindingFlags.Instance|BindingFlags.NonPublic).Invoke(input,new object[]{reject});Check(reject.Effect==DragDropEffects.None,"invalid drop accepted");
                typeof(Control).GetMethod("OnDragDrop",BindingFlags.Instance|BindingFlags.NonPublic).Invoke(input,new object[]{reject});Check(input.Text==dropRoot,"invalid drop changed input");
            }
            Console.WriteLine("THEME_TASK_AND_DRAG_CONTRACT_PASS");
            Console.WriteLine("UI_LAYOUT_AND_STATE_PASS");
        }
    }
}
