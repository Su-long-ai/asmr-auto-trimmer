using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Security.Cryptography;
using System.Text;
using System.Reflection;
using System.Threading.Tasks;
using System.Windows.Forms;

[assembly: System.Reflection.AssemblyTitle("ASMR Auto Trimmer")]
[assembly: System.Reflection.AssemblyDescription("Preference-trained automatic ASMR ear-licking trimmer")]
[assembly: System.Reflection.AssemblyCompany("Su-long-ai")]
[assembly: System.Reflection.AssemblyProduct("ASMR Auto Trimmer")]
[assembly: System.Reflection.AssemblyInformationalVersion("0.8.1")]
[assembly: System.Reflection.AssemblyVersion("0.8.1.0")]
[assembly: System.Reflection.AssemblyFileVersion("0.8.1.0")]

namespace ASMRAutoTrimmer
{
    sealed class InstallPausedException : Exception { }
    sealed class InstallCanceledException : Exception { }

    sealed class ReuseProfile
    {
        public string Backend = "cuda";
        public string M2dOnnx = "";
        public string Python = "";
        public string ModelRoot = "";
        public string M2dRepo = "";
        public string M2dCheckpoint = "";
        public string AudioSetFitSrc = "";
        public string M2dTorchScript = "";
        public string AtstRepo = "";
        public string AtstCheckpoint = "";
        public string Source = "";

        public Dictionary<string, string> EnvironmentMap()
        {
            var d = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            d["ASMR_BACKEND"] = Backend;
            if(Backend=="directml")d["ASMR_M2D_ONNX"] = M2dOnnx;
            d["ASMR_PYTHON"] = Python;
            d["ASMR_V9_PYTHON"] = Python;
            d["ASMR_MODEL_ROOT"] = ModelRoot;
            if(Backend=="cuda" && Directory.Exists(M2dRepo))d["ASMR_M2D_REPO"] = M2dRepo;
            if(File.Exists(M2dCheckpoint))d["ASMR_M2D_CHECKPOINT"] = M2dCheckpoint;

            if (File.Exists(M2dTorchScript)) d["ASMR_M2D_TORCHSCRIPT"] = M2dTorchScript;
            d["PYTHONDONTWRITEBYTECODE"] = "1";
            d["HF_DATASETS_OFFLINE"] = "1";
            d["HF_HUB_OFFLINE"] = "1";
            d["TRANSFORMERS_OFFLINE"] = "1";
            d["HF_HUB_DISABLE_PROGRESS_BARS"] = "1";
            d["TOKENIZERS_PARALLELISM"] = "false";
            return d;
        }
    }

    public class MainForm : Form
    {
        const string AppVersion = "0.8.1";
        const string RuntimeUrl = "https://github.com/Su-long-ai/asmr-auto-trimmer/releases/download/v0.8.1/runtime-v0.8.1.zip";
        const long ExpectedM2dWeightBytes = 1694677655L;

        readonly string AppBase;
        readonly string RuntimeRoot;
        readonly string ReuseProfilePath;

        readonly TextBox inputBox = new TextBox();
        string[] pickedInputs;
        bool applyingInputSelection;
        string autoOutputPath="";
        string jobSourceDetails="";
        readonly TextBox outputBox = new TextBox();
        readonly TextBox logBox = new LogTextBox();
        readonly Button logDetailButton = new MotionButton();
        readonly StringBuilder rawLog = new StringBuilder();
        readonly StringBuilder simpleLog = new StringBuilder();
        bool detailedLog;
        readonly ComboBox outputModeBox = new WorkspaceComboBox();
        readonly ComboBox outputFormatBox = new WorkspaceComboBox();
        readonly CheckBox gpuCheck = new MonoCheckBox();
        readonly Button checkButton = new MotionButton();
        readonly Button installButton = new MotionButton();
        readonly Button pauseButton = new MotionButton();
        readonly Button cancelButton = new MotionButton();
        readonly Button runButton = new MotionButton();
        readonly Button openButton = new MotionButton();
        readonly Button themeButton = new MotionButton();
        readonly Label status = new Label();
        readonly BusyLine busyLine = new BusyLine();
        readonly FrameScheduler frameScheduler;
        enum JobPhase {Draft,Running,Completed,Failed}
        JobPhase jobPhase=JobPhase.Draft;
        readonly Stopwatch jobClock=new Stopwatch();
        readonly System.Windows.Forms.Timer jobTimer=new System.Windows.Forms.Timer();
        string jobInput="",jobOutput="",jobOptions="";
        Label jobHeading,jobStateLabel,jobNameLabel,jobTimeLabel,jobOptionsLabel,jobDestinationLabel;


        readonly object processLock = new object();
        readonly object logLock = new object();
        readonly Queue<string> logQueue = new Queue<string>();
        bool logFlushPosted;
        Process currentProcess;
        volatile bool installRunning;
        volatile bool pauseRequested;
        volatile bool cancelRequested;

        // All layout constants are 96-DPI logical units. The manifest opts in
        // before any HWND exists, so our fonts stay native, not bitmap-stretched.
        static readonly float UiScale=ReadSystemScale();
        [System.Runtime.InteropServices.DllImport("user32.dll")] static extern uint GetDpiForSystem();
        static float ReadSystemScale()
        {
            try {uint dpi=GetDpiForSystem();if(dpi>0)return dpi/96f;}
            catch(EntryPointNotFoundException) {}
            using(var g=Graphics.FromHwnd(IntPtr.Zero))return Math.Max(1f,g.DpiX/96f);
        }
        static int Px(float value){return (int)Math.Round(value*UiScale,MidpointRounding.AwayFromZero);}
        static Size LogicalSize(int w,int h){return new Size(Px(w),Px(h));}
        static Padding Pad(int all){return new Padding(Px(all));}
        static Padding Pad(int l,int t,int r,int b){return new Padding(Px(l),Px(t),Px(r),Px(b));}

        // Version-isolated adapter; external model and Python profile is reused.
        static string SelectRuntimeRoot(string appBase)
        {
            return Path.Combine(appBase,AppVersion);
        }

        public MainForm()
        {
            frameScheduler=new FrameScheduler(this);
#if LOCAL_PREVIEW
            AppBase=Path.Combine(AppDomain.CurrentDomain.BaseDirectory,"local-multi-preview-data");
            ReuseProfilePath=Path.Combine(AppBase,"reuse-profile.env");
            RuntimeRoot=Path.Combine(AppBase,"runtime");
#else
            AppBase = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "ASMR-Auto-Trimmer"
            );
            ReuseProfilePath = Path.Combine(AppBase, "reuse-profile.env");
            RuntimeRoot = SelectRuntimeRoot(AppBase);
#endif

            DarkTheme=!SystemInformation.HighContrast;
            Text = "ASMR Auto Trimmer v" + AppVersion;
#if LOCAL_PREVIEW
            Text+=" · 多选预览";
#endif
            StartPosition = FormStartPosition.CenterScreen;
            AutoScaleMode = AutoScaleMode.None;
            Font = new Font("Microsoft YaHei UI", 9F);
            BackColor = Canvas;
            ForeColor = Ink;
            ClientSize = LogicalSize(1040,710);
            MinimumSize = SizeFromClientSize(LogicalSize(844,641));
            DoubleBuffered = true;
            Icon = MakeWindowIcon();
            SuspendLayout();
            BuildModernLayout();
            ResumeLayout(true);

            Append("Runtime: " + RuntimeRoot);
            Append("复用配置: " + ReuseProfilePath);
            Append("“检查环境”只读取本机状态，不联网、不下载、不安装。");
            Append("若已有兼容 Python/模型，会优先复用；只有确实缺失时才进入下载。");
            Append("已准备 NextGen 连续好段剪辑。任选音频后点击开始处理。");
            Append("NextGen 单轨格式可选：FLAC / WAV / M4A / MP3；合并专辑仍输出 FLAC。");
            Append("处理均在本地完成，不上传源音频。");
        }

        // A monochrome, restrained workspace. Layout and micro-interactions only:
        // the native controls still own focus, input, accessibility and click handling.
        // Semantic neutral palettes: changing appearance does not recreate
        // controls or touch the engine, selected paths or runtime.
        static bool DarkTheme=true;
        static Color Tone(int light,int dark)
        {
            int value=DarkTheme?dark:light;return Color.FromArgb(value,value,value);
        }
        static Color Canvas {get{return Tone(255,27);}}
        static Color Ink {get{return Tone(24,242);}}
        static Color Muted {get{return Tone(105,167);}}
        static Color Line {get{return Tone(224,56);}}
        static Color ConsoleBg {get{return Tone(255,27);}}
        static Color InspectorBg {get{return Tone(248,34);}}
        static Color ToolbarBg {get{return Tone(250,40);}}
        static Color ConsoleFg {get{return Tone(58,213);}}
        static Color FieldBg {get{return Tone(255,44);}}
        static Color PopupBg {get{return Tone(255,37);}}
        static Color PopupBorder {get{return Tone(208,78);}}
        enum PaintRole {Surface,Inspector,Toolbar,Field,Console,TextInk,TextMuted,Cue}
        void Mark(Control c,PaintRole role){c.Tag=role;ApplyRole(c);}
        static void ApplyRole(Control c)
        {
            if(c.Tag is PaintRole)
            {
                switch((PaintRole)c.Tag)
                {
                    case PaintRole.Surface:c.BackColor=Canvas;break;
                    case PaintRole.Inspector:c.BackColor=InspectorBg;break;
                    case PaintRole.Toolbar:c.BackColor=ToolbarBg;break;
                    case PaintRole.Field:c.BackColor=FieldBg;c.ForeColor=Ink;break;
                    case PaintRole.Console:c.BackColor=ConsoleBg;c.ForeColor=ConsoleFg;break;
                    case PaintRole.TextInk:c.ForeColor=Ink;break;
                    case PaintRole.TextMuted:c.ForeColor=Muted;break;
                    case PaintRole.Cue:c.BackColor=FieldBg;c.ForeColor=Muted;break;
                }
            }
            if(c is MotionButton){c.BackColor=Canvas;c.ForeColor=Ink;}
            if(c is MonoCheckBox)c.ForeColor=Ink;
            if(c is FieldFrame){c.BackColor=FieldBg;((FieldFrame)c).RefreshAppearance();}
        }
        static void Retheme(Control c)
        {
            ApplyRole(c);
            foreach(Control child in c.Controls)Retheme(child);
        }
        [System.Runtime.InteropServices.DllImport("dwmapi.dll")]
        static extern int DwmSetWindowAttribute(IntPtr hwnd,int attribute,ref int value,int bytes);
        [System.Runtime.InteropServices.DllImport("user32.dll")]
        static extern bool SetWindowPos(IntPtr hwnd,IntPtr after,int x,int y,int width,int height,uint flags);
        [System.Runtime.InteropServices.DllImport("user32.dll")]
        static extern bool RedrawWindow(IntPtr hwnd,IntPtr rect,IntPtr region,uint flags);
        void ApplyCaptionTheme()
        {
            if(!IsHandleCreated)return;
            try {int on=DarkTheme&&!SystemInformation.HighContrast?1:0;DwmSetWindowAttribute(Handle,20,ref on,sizeof(int));int caption=SystemInformation.HighContrast?-1:(DarkTheme?0x252525:0xF8F8F8);int captionText=SystemInformation.HighContrast?-1:(DarkTheme?0xE8E8E8:0x282828);DwmSetWindowAttribute(Handle,35,ref caption,sizeof(int));DwmSetWindowAttribute(Handle,36,ref captionText,sizeof(int));RedrawWindow(Handle,IntPtr.Zero,IntPtr.Zero,0x401);}
            catch(DllNotFoundException){}catch(EntryPointNotFoundException){}
        }
        protected override void OnHandleCreated(EventArgs e){base.OnHandleCreated(e);ApplyCaptionTheme();}
        protected override void OnLocationChanged(EventArgs e){base.OnLocationChanged(e);if(frameScheduler!=null)frameScheduler.InvalidateDisplayTiming();}
        static void SuspendTree(Control c,List<Control> suspended)
        {
            c.SuspendLayout();suspended.Add(c);
            foreach(Control child in c.Controls)SuspendTree(child,suspended);
        }
        void ToggleTheme()
        {
            if(SystemInformation.HighContrast)return;
            var suspended=new List<Control>();SuspendTree(this,suspended);
            try
            {
                DarkTheme=!DarkTheme;BackColor=Canvas;ForeColor=Ink;Retheme(this);
                themeButton.Text=DarkTheme?"浅色外观":"深色外观";themeButton.AccessibleName=themeButton.Text;
            }
            finally
            {
                for(int i=suspended.Count-1;i>=0;i--)suspended[i].ResumeLayout(false);
            }
            ApplyCaptionTheme();Invalidate(true);
        }
        static GraphicsPath Rounded(RectangleF r,float radius)
        {
            var path=new GraphicsPath();
            if(r.Width<=0 || r.Height<=0) return path;
            float d=Math.Min(radius*2f,Math.Min(r.Width,r.Height));
            if(d<1f) { path.AddRectangle(r); return path; }
            path.AddArc(r.X,r.Y,d,d,180,90);
            path.AddArc(r.Right-d,r.Y,d,d,270,90);
            path.AddArc(r.Right-d,r.Bottom-d,d,d,0,90);
            path.AddArc(r.X,r.Bottom-d,d,d,90,90);
            path.CloseFigure();
            return path;
        }
        static Color Blend(Color a,Color b,float t)
        {
            t=Math.Max(0f,Math.Min(1f,t));
            return Color.FromArgb((int)Math.Round(a.R+(b.R-a.R)*t),
                (int)Math.Round(a.G+(b.G-a.G)*t),(int)Math.Round(a.B+(b.B-a.B)*t));
        }
        static Color BackgroundOf(Control c)
        {
            for(Control p=c;p!=null;p=p.Parent)
                if(p.BackColor.A==255)return p.BackColor;
            return Canvas;
        }
        // One shared, coalescing UI frame pump, active only while a visual
        // transition needs it. No global timer-resolution changes or spinning.
        // Windows 10 1803+ supports the high-resolution one-shot waitable timer.
        sealed class FrameScheduler:IDisposable
        {
            readonly MainForm form;
            readonly List<FrameTimer> clients=new List<FrameTimer>();
            readonly System.Threading.AutoResetEvent wake=new System.Threading.AutoResetEvent(false);
            System.Threading.Thread worker;
            volatile bool closing;
            volatile int cadence;
            int pending;
            int measuredRefresh;
            int motionPeriod;bool refreshDirty=true;
            public int MotionInterval {get{return motionPeriod==0?8:motionPeriod;}}
            public int DisplayRefreshHz {get{return measuredRefresh;}}
            public bool HighResolutionAvailable {get;private set;}
            public int ActiveClients {get{return clients.Count;}}
            [System.Runtime.InteropServices.DllImport("kernel32.dll",CharSet=System.Runtime.InteropServices.CharSet.Unicode,SetLastError=true)]
            static extern IntPtr CreateWaitableTimerExW(IntPtr attributes,string name,uint flags,uint access);
            [System.Runtime.InteropServices.DllImport("kernel32.dll",SetLastError=true)]
            static extern bool SetWaitableTimer(IntPtr timer,ref long due,int period,IntPtr completion,IntPtr argument,bool resume);
            [System.Runtime.InteropServices.DllImport("kernel32.dll")] static extern uint WaitForSingleObject(IntPtr handle,uint milliseconds);
            [System.Runtime.InteropServices.DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr handle);
            [System.Runtime.InteropServices.DllImport("gdi32.dll")] static extern int GetDeviceCaps(IntPtr dc,int index);
            public FrameScheduler(MainForm owner){form=owner;}
            void MeasureDisplay()
            {
                int rate=0;
                try
                {
                    using(var g=form.CreateGraphics())
                    {
                        IntPtr dc=g.GetHdc();try{rate=GetDeviceCaps(dc,116);}finally{g.ReleaseHdc(dc);}
                    }
                }
                catch{}
                measuredRefresh=rate;
                // 4ms at 240Hz, 7ms at 144Hz. Short discrete gestures also
                // get 8ms sampling on nominal 60Hz/unknown refresh displays.
                motionPeriod=rate>=100&&rate<=500?Math.Max(4,Math.Min(8,(int)Math.Round(1000.0/rate))):8;
            }
            public void InvalidateDisplayTiming(){refreshDirty=true;}
            public void Add(FrameTimer timer)
            {
                if(closing)return;
                if(motionPeriod==0||refreshDirty){MeasureDisplay();refreshDirty=false;}
                if(!clients.Contains(timer))clients.Add(timer);
                RefreshCadence();
                if(worker==null)
                {
                    worker=new System.Threading.Thread(Worker);worker.IsBackground=true;worker.Name="ASMR UI frame pulse";worker.Start();
                }
                wake.Set();
            }
            public void Remove(FrameTimer timer)
            {
                if(closing)return;
                clients.Remove(timer);RefreshCadence();
                if(worker!=null)wake.Set();
            }
            void RefreshCadence()
            {
                int interval=0;
                foreach(var c in clients){int p=c.EffectiveInterval(this);if(interval==0||p<interval)interval=p;}
                cadence=interval;
            }
            void Pulse()
            {
                if(closing)return;
                var copy=clients.ToArray();long now=Stopwatch.GetTimestamp();
                foreach(var timer in copy)timer.Fire(now,this);
            }
            void Worker()
            {
                IntPtr native=IntPtr.Zero;
                try
                {
                    try{native=CreateWaitableTimerExW(IntPtr.Zero,null,2,0x00100002);}catch(DllNotFoundException){}catch(EntryPointNotFoundException){}
                    HighResolutionAvailable=native!=IntPtr.Zero;
                    while(!closing)
                    {
                        int delay=cadence;
                        if(delay<=0){wake.WaitOne();continue;}
                        if(native!=IntPtr.Zero)
                        {
                            long due=-10000L*delay;
                            if(!SetWaitableTimer(native,ref due,0,IntPtr.Zero,IntPtr.Zero,false)||WaitForSingleObject(native,(uint)(delay+100))!=0)
                                wake.WaitOne(delay);
                        }
                        else wake.WaitOne(delay);
                        if(closing||cadence<=0||System.Threading.Interlocked.CompareExchange(ref pending,1,0)!=0)continue;
                        try
                        {
                            if(!form.IsHandleCreated||form.IsDisposed){System.Threading.Interlocked.Exchange(ref pending,0);continue;}
                            form.BeginInvoke(new Action(delegate{
                                try{Pulse();}
                                finally{System.Threading.Interlocked.Exchange(ref pending,0);}
                            }));
                        }
                        catch(InvalidOperationException){System.Threading.Interlocked.Exchange(ref pending,0);}
                    }
                }
                finally{if(native!=IntPtr.Zero)CloseHandle(native);wake.Dispose();}
            }
            public void Dispose()
            {
                if(closing)return;
                closing=true;cadence=0;clients.Clear();
                if(worker==null)wake.Dispose();else{try{wake.Set();}catch(ObjectDisposedException){}}
            }
        }
        sealed class FrameTimer:IDisposable
        {
            readonly Control owner;
            readonly bool matchRefresh;
            FrameScheduler scheduler;
            System.Windows.Forms.Timer fallback;
            long lastTick;
            bool enabled;
            public int Interval {get;set;}
            public bool Enabled {get{return enabled;}}
            public event EventHandler Tick;
            public FrameTimer(Control control,bool highRate){owner=control;matchRefresh=highRate;Interval=highRate?4:16;}
            public int EffectiveInterval(FrameScheduler clock){return matchRefresh?clock.MotionInterval:Math.Max(4,Interval);}
            public void Start()
            {
                if(enabled||owner.IsDisposed)return;
                enabled=true;lastTick=0;
                var main=owner.FindForm() as MainForm;
                if(main!=null&&main.IsHandleCreated&&main.frameScheduler!=null)
                {scheduler=main.frameScheduler;scheduler.Add(this);}
                else
                {
                    fallback=new System.Windows.Forms.Timer();fallback.Interval=Math.Max(8,Interval);
                    fallback.Tick+=delegate{Fire(Stopwatch.GetTimestamp(),null);};fallback.Start();
                }
            }
            public void Fire(long now,FrameScheduler clock)
            {
                if(!enabled||owner.IsDisposed)return;
                int period=clock==null?Interval:EffectiveInterval(clock);
                if(lastTick!=0&&(now-lastTick)*1000.0/Stopwatch.Frequency<Math.Max(1,period-1))return;
                lastTick=now;var h=Tick;if(h!=null)h(this,EventArgs.Empty);
                // Paint only this affected control; missed frames are dropped
                // instead of accumulating a UI-thread callback backlog.
                if(owner.IsHandleCreated&&owner.Visible&&!owner.IsDisposed)owner.Update();
            }
            public void Stop()
            {
                if(!enabled)return;
                enabled=false;
                if(scheduler!=null){scheduler.Remove(this);scheduler=null;}
                if(fallback!=null){fallback.Stop();fallback.Dispose();fallback=null;}
            }
            public void Dispose(){Stop();}
        }
        sealed class MotionButton : Button
        {
            readonly FrameTimer animation;
            readonly Stopwatch clock=new Stopwatch();
            float hover,press,fromHover,fromPress,toHover,toPress;
            bool pointerOn,mouseDown,keyDown;
            public bool Primary { get; set; }
            public bool Filled { get; set; }
            public MotionButton()
            {
                SetStyle(ControlStyles.UserPaint|ControlStyles.AllPaintingInWmPaint|
                         ControlStyles.OptimizedDoubleBuffer|ControlStyles.ResizeRedraw,true);
                FlatStyle=FlatStyle.Flat;
                FlatAppearance.BorderSize=0;
                UseVisualStyleBackColor=false;
                animation=new FrameTimer(this,true);
                animation.Tick+=delegate{Advance();};
            }
            void Advance()
            {
                float raw=Math.Min(1f,(float)clock.Elapsed.TotalMilliseconds/120f);
                float t=1f-(1f-raw)*(1f-raw)*(1f-raw);
                hover=fromHover+(toHover-fromHover)*t;
                press=fromPress+(toPress-fromPress)*t;
                if(raw>=1f) { animation.Stop(); clock.Stop(); }
                Invalidate();
            }
            void SetTarget()
            {
                if(animation==null || IsDisposed || Disposing) return;
                float h=Enabled&&pointerOn?1f:0f;
                float p=Enabled&&(keyDown||(mouseDown&&pointerOn))?1f:0f;
                if(!Enabled || !Visible || !SystemInformation.IsMenuAnimationEnabled || SystemInformation.HighContrast)
                {
                    animation.Stop(); clock.Stop(); hover=toHover=h; press=toPress=p; Invalidate(); return;
                }
                if(toHover==h && toPress==p) { Invalidate(); return; }
                fromHover=hover; fromPress=press; toHover=h; toPress=p;
                clock.Restart(); animation.Start(); Invalidate();
            }
            protected override void OnMouseEnter(EventArgs e) { base.OnMouseEnter(e); pointerOn=true; SetTarget(); }
            protected override void OnMouseLeave(EventArgs e) { base.OnMouseLeave(e); pointerOn=false; SetTarget(); }
            protected override void OnMouseMove(MouseEventArgs e)
            { base.OnMouseMove(e); bool inside=ClientRectangle.Contains(e.Location); if(pointerOn!=inside){pointerOn=inside;SetTarget();} }
            protected override void OnMouseDown(MouseEventArgs e)
            { base.OnMouseDown(e); if(e.Button==MouseButtons.Left){pointerOn=ClientRectangle.Contains(e.Location);mouseDown=true;SetTarget();} }
            protected override void OnMouseUp(MouseEventArgs e)
            { mouseDown=false;pointerOn=ClientRectangle.Contains(e.Location);SetTarget();base.OnMouseUp(e); }
            protected override void OnMouseCaptureChanged(EventArgs e)
            { base.OnMouseCaptureChanged(e); if(!Capture){mouseDown=false;SetTarget();} }
            protected override void OnKeyDown(KeyEventArgs e)
            { if(e.KeyCode==Keys.Space||e.KeyCode==Keys.Enter){keyDown=true;SetTarget();}base.OnKeyDown(e); }
            protected override void OnKeyUp(KeyEventArgs e)
            { if(e.KeyCode==Keys.Space||e.KeyCode==Keys.Enter){keyDown=false;SetTarget();}base.OnKeyUp(e); }
            protected override void OnLostFocus(EventArgs e) { keyDown=false;mouseDown=false;SetTarget();base.OnLostFocus(e); }
            protected override void OnGotFocus(EventArgs e) { base.OnGotFocus(e);Invalidate(); }
            protected override void OnEnabledChanged(EventArgs e)
            { base.OnEnabledChanged(e); if(!Enabled){pointerOn=false;mouseDown=false;keyDown=false;}Cursor=Enabled?Cursors.Hand:Cursors.Default;SetTarget(); }
            protected override void OnVisibleChanged(EventArgs e)
            { base.OnVisibleChanged(e); if(!Visible){pointerOn=false;mouseDown=false;keyDown=false;}SetTarget(); }
            protected override void OnPaint(PaintEventArgs e)
            {
                if(SystemInformation.HighContrast){base.OnPaint(e);return;}
                var g=e.Graphics;g.Clear(BackgroundOf(Parent));g.SmoothingMode=SmoothingMode.AntiAlias;
                float u=UiScale;
                // Fixed hitbox; only the painted surface compresses slightly on press.
                float inset=2f*u+2f*u*press;
                var r=new RectangleF(inset,inset,Math.Max(1f,Width-2f*inset-1f),Math.Max(1f,Height-2f*inset-1f));
                Color normal=Primary?Ink:(Filled?Tone(240,49):Tone(255,39));
                Color hot=Primary?Tone(60,222):Tone(237,57);
                Color active=Primary?Tone(12,187):Tone(219,66);
                Color fill=Enabled?Blend(Blend(normal,hot,hover),active,press):Tone(248,35);
                Color border=Enabled?(Primary?fill:Blend(Tone(212,78),Tone(162,111),hover)):Tone(235,52);
                Color fg=Enabled?(Primary?Canvas:Ink):Tone(166,119);
                using(var path=Rounded(r,7f*u))
                using(var brush=new SolidBrush(fill))
                using(var pen=new Pen(border,Math.Max(1f,u)))
                {g.FillPath(brush,path);g.DrawPath(pen,path);}
                if(Enabled&&Focused&&ShowFocusCues)
                {
                    var fr=new RectangleF(0.8f*u,0.8f*u,Math.Max(1f,Width-1.6f*u-1f),Math.Max(1f,Height-1.6f*u-1f));
                    using(var path=Rounded(fr,9f*u))using(var pen=new Pen(Tone(105,180),1.4f*u))g.DrawPath(pen,path);
                }
                TextRenderer.DrawText(g,Text,Font,Rectangle.Round(r),fg,
                    TextFormatFlags.HorizontalCenter|TextFormatFlags.VerticalCenter|TextFormatFlags.SingleLine|
                    TextFormatFlags.EndEllipsis|TextFormatFlags.PreserveGraphicsClipping);
            }
            protected override void Dispose(bool disposing)
            {if(disposing&&animation!=null){animation.Stop();animation.Dispose();}base.Dispose(disposing);}
        }
        sealed class MonoCheckBox : CheckBox
        {
            public bool SwitchStyle { get; set; }
            public bool IndicatorStyle { get; set; }
            readonly FrameTimer switchTimer;
            readonly Stopwatch switchClock=new Stopwatch();
            float switchPosition,switchFrom,switchTarget;
            void AdvanceSwitch()
            {
                float t=Math.Min(1f,(float)switchClock.Elapsed.TotalMilliseconds/120f);
                float ease=1-(1-t)*(1-t)*(1-t);
                switchPosition=switchFrom+(switchTarget-switchFrom)*ease;
                if(t>=1){switchTimer.Stop();switchClock.Stop();}
                Invalidate();
            }
            void SetSwitchTarget()
            {
                if(switchTimer==null||IsDisposed||Disposing)return;
                float target=Checked?1f:0f;
                if(!SwitchStyle||!Enabled||!Visible||!SystemInformation.IsMenuAnimationEnabled||SystemInformation.HighContrast)
                {switchTimer.Stop();switchClock.Stop();switchPosition=switchTarget=target;Invalidate();return;}
                if(switchTarget==target){Invalidate();return;}
                switchFrom=switchPosition;switchTarget=target;switchClock.Restart();switchTimer.Start();Invalidate();
            }
            public MonoCheckBox()
            {
                SetStyle(ControlStyles.UserPaint|ControlStyles.AllPaintingInWmPaint|ControlStyles.OptimizedDoubleBuffer|ControlStyles.ResizeRedraw,true);
                switchTimer=new FrameTimer(this,true);switchTimer.Tick+=delegate{AdvanceSwitch();};
            }
            protected override void OnCheckedChanged(EventArgs e) {base.OnCheckedChanged(e);SetSwitchTarget();}
            protected override void OnEnabledChanged(EventArgs e) {base.OnEnabledChanged(e);Cursor=SwitchStyle&&Enabled?Cursors.Hand:Cursors.Default;SetSwitchTarget();}
            protected override void OnVisibleChanged(EventArgs e) {base.OnVisibleChanged(e);SetSwitchTarget();}
            protected override void Dispose(bool disposing) {if(disposing&&switchTimer!=null){switchTimer.Stop();switchTimer.Dispose();}base.Dispose(disposing);}
            protected override void OnPaint(PaintEventArgs e)
            {
                if(SystemInformation.HighContrast){base.OnPaint(e);return;}
                var g=e.Graphics;var background=BackgroundOf(Parent);g.Clear(background);g.SmoothingMode=SmoothingMode.AntiAlias;
                float u=UiScale;
                if(SwitchStyle)
                {
                    float h=21f*u,w=37f*u;
                    var rail=new RectangleF(Width-w-2*u,(Height-h)/2f,w,h);
                    Color rc=Enabled?Blend(Tone(198,74),Ink,switchPosition):Tone(222,54);
                    using(var path=Rounded(rail,h/2f))using(var fill=new SolidBrush(rc))g.FillPath(fill,path);
                    float knob=17f*u;float nx=rail.Left+2*u+(rail.Width-knob-4*u)*switchPosition;
                    using(var fill=new SolidBrush(Blend(Tone(255,163),Canvas,switchPosition)))g.FillEllipse(fill,nx,rail.Y+2*u,knob,knob);
                    TextRenderer.DrawText(g,Text,Font,new Rectangle(0,0,Math.Max(1,(int)rail.X-Px(8)),Height),Enabled?Ink:Muted,
                        TextFormatFlags.Left|TextFormatFlags.VerticalCenter|TextFormatFlags.SingleLine|TextFormatFlags.EndEllipsis);
                    if(Enabled&&Focused&&ShowFocusCues)ControlPaint.DrawFocusRectangle(g,new Rectangle(0,1,Width-1,Height-2),Ink,background);
                    return;
                }
                float d=15f*u;var r=new RectangleF(1.5f*u,(Height-d)/2f,d,d);
                Color stroke=Tone(165,117);
                using(var path=Rounded(r,IndicatorStyle?d/2f:3f*u))
                {
                    using(var fill=new SolidBrush(Checked?Tone(89,187):background))g.FillPath(fill,path);
                    using(var pen=new Pen(Checked?Tone(89,187):stroke,Math.Max(1f,u)))g.DrawPath(pen,path);
                }
                if(Checked)
                {
                    using(var pen=new Pen(Canvas,1.7f*u))
                    {
                        pen.StartCap=LineCap.Round;pen.EndCap=LineCap.Round;pen.LineJoin=LineJoin.Round;
                        g.DrawLines(pen,new[]{new PointF(r.X+3.3f*u,r.Y+7.4f*u),new PointF(r.X+6.2f*u,r.Y+10.3f*u),new PointF(r.X+11.4f*u,r.Y+4.8f*u)});
                    }
                }
                int left=(int)Math.Ceiling(23f*u);
                TextRenderer.DrawText(g,Text,Font,new Rectangle(left,0,Math.Max(1,Width-left),Height),IndicatorStyle?Ink:(Enabled?Ink:Muted),
                    TextFormatFlags.Left|TextFormatFlags.VerticalCenter|TextFormatFlags.SingleLine|TextFormatFlags.EndEllipsis);
                if(Enabled&&Focused&&ShowFocusCues)ControlPaint.DrawFocusRectangle(g,new Rectangle(left,2,Math.Max(1,Width-left-1),Math.Max(1,Height-4)),Ink,background);
            }
        }
        sealed class SectionBand : Panel
        {
            public SectionBand() {BackColor=Canvas;Padding=Pad(0,9,0,12);DoubleBuffered=true;}
            protected override void OnPaint(PaintEventArgs e)
            {
                base.OnPaint(e);
                using(var pen=new Pen(Line))e.Graphics.DrawLine(pen,0,Height-1,Width-1,Height-1);
            }
        }
        // CB_GETCURSEL may expose a transient hover index while the popup is
        // open. Worse, WM_DRAWITEM for the old row (ODA_SELECT, unselected)
        // comes before that index changes. Never use it to paint an open
        // menu's checkmark: stale checks otherwise survive incremental paint.
        sealed class WorkspaceComboBox:ComboBox
        {
            int committedAtOpen=-1;
            bool popupOpen;
            public int VisualSelectionIndex {get{return popupOpen?committedAtOpen:SelectedIndex;}}
            public int PopupMarkerIndex {get{return committedAtOpen<0?SelectedIndex:committedAtOpen;}}
            protected override void OnDropDown(EventArgs e)
            {
                committedAtOpen=SelectedIndex;popupOpen=true;
                base.OnDropDown(e);
            }
            protected override void OnDropDownClosed(EventArgs e)
            {
                popupOpen=false;
                base.OnDropDownClosed(e);
            }
        }
        static int DisplaySelection(ComboBox c)
        {
            var m=c as WorkspaceComboBox;return m==null?c.SelectedIndex:m.VisualSelectionIndex;
        }
        // Keep the true Windows ComboBox/list HWND, selection, accessibility,
        // keyboard navigation, outside-click dismissal and native placement.
        // Decorate only the transient popup's narrow non-client edge and shape.
        sealed class ComboPopupChrome:NativeWindow,IDisposable
        {
            [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
            struct Rect{public int L,T,R,B;}
            [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
            struct ComboInfo{public int cbSize;public Rect Item,Button;public uint ButtonState;public IntPtr Combo,Edit,List;}
            [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
            struct WindowPos{public IntPtr Hwnd,After;public int X,Y,Width,Height;public uint Flags;}
            [System.Runtime.InteropServices.DllImport("user32.dll")]static extern bool GetComboBoxInfo(IntPtr hwnd,ref ComboInfo info);
            [System.Runtime.InteropServices.DllImport("user32.dll")]static extern bool GetWindowRect(IntPtr hwnd,out Rect rect);
            [System.Runtime.InteropServices.DllImport("user32.dll")]static extern IntPtr GetWindowDC(IntPtr hwnd);
            [System.Runtime.InteropServices.DllImport("user32.dll")]static extern bool InvalidateRect(IntPtr hwnd,IntPtr rect,bool erase);
            [System.Runtime.InteropServices.DllImport("user32.dll")]static extern int ReleaseDC(IntPtr hwnd,IntPtr dc);
            [System.Runtime.InteropServices.DllImport("gdi32.dll")]static extern IntPtr CreateRoundRectRgn(int l,int t,int r,int b,int ew,int eh);
            [System.Runtime.InteropServices.DllImport("user32.dll")]static extern int SetWindowRgn(IntPtr hwnd,IntPtr region,bool redraw);
            [System.Runtime.InteropServices.DllImport("gdi32.dll")]static extern bool DeleteObject(IntPtr h);
            [System.Runtime.InteropServices.DllImport("user32.dll")]static extern bool SetWindowPos(IntPtr hwnd,IntPtr after,int x,int y,int w,int h,uint flags);
            readonly ComboBox owner;
            readonly Control field;
            int regionWidth,regionHeight;
            bool shaping;
            public ComboPopupChrome(ComboBox combo)
            {
                owner=combo;field=combo.Parent;
                var info=new ComboInfo();info.cbSize=System.Runtime.InteropServices.Marshal.SizeOf(typeof(ComboInfo));
                if(GetComboBoxInfo(combo.Handle,ref info)&&info.List!=IntPtr.Zero)AssignHandle(info.List);
            }
            Rectangle Target(int height)
            {
                Rectangle f=field.RectangleToScreen(field.ClientRectangle);
                var target=new Rectangle(f.X,f.Bottom+Px(4),f.Width,height);
                var screen=Screen.FromControl(field).WorkingArea;
                // Preserve the nonactivating offscreen test harness; on a real
                // display keep the control and menu aligned within its work area.
                if(screen.IntersectsWith(f))
                {
                    if(target.Bottom>screen.Bottom&&f.Y-Px(4)-height>=screen.Top)target.Y=f.Y-Px(4)-height;
                    target.Y=Math.Max(screen.Top,Math.Min(screen.Bottom-height,target.Y));
                    target.X=Math.Max(screen.Left,Math.Min(screen.Right-target.Width,target.X));
                }
                return target;
            }
            public void Align()
            {
                if(Handle==IntPtr.Zero||!owner.DroppedDown)return;
                Rect r;if(!GetWindowRect(Handle,out r))return;
                var t=Target(r.B-r.T);
                if(t.X!=r.L||t.Y!=r.T||t.Width!=r.R-r.L)
                    SetWindowPos(Handle,IntPtr.Zero,t.X,t.Y,t.Width,t.Height,0x0014);
                Shape();DrawBorder();InvalidateRect(Handle,IntPtr.Zero,false);
            }
            void Shape()
            {
                if(shaping||Handle==IntPtr.Zero)return;
                Rect r;if(!GetWindowRect(Handle,out r))return;
                int width=r.R-r.L,height=r.B-r.T;
                if(width<8||height<8||(width==regionWidth&&height==regionHeight))return;
                shaping=true;
                try
                {
                    var region=CreateRoundRectRgn(0,0,width+1,height+1,Px(13),Px(13));
                    if(region==IntPtr.Zero)return;
                    if(SetWindowRgn(Handle,region,true)==0)DeleteObject(region);
                    else {regionWidth=width;regionHeight=height;}
                }
                finally{shaping=false;}
            }
            void DrawBorder()
            {
                if(Handle==IntPtr.Zero)return;
                Rect r;if(!GetWindowRect(Handle,out r))return;
                int width=r.R-r.L,height=r.B-r.T;
                if(width<8||height<8)return;
                IntPtr dc=GetWindowDC(Handle);if(dc==IntPtr.Zero)return;
                try
                {
                    using(var g=Graphics.FromHdc(dc))
                    {
                        g.SmoothingMode=SmoothingMode.AntiAlias;
                        // Cover the OS border (including the focused blue variant)
                        // with the menu's own neutral outline.
                        using(var pen=new Pen(PopupBg,Math.Max(2f,2f*UiScale)))
                            g.DrawRectangle(pen,0,0,width-1,height-1);
                        using(var path=Rounded(new RectangleF(.6f,.6f,width-2f,height-2f),6f*UiScale))
                        using(var pen=new Pen(PopupBorder,Math.Max(1f,UiScale)))g.DrawPath(pen,path);
                    }
                }
                finally{ReleaseDC(Handle,dc);}
            }
            protected override void WndProc(ref Message m)
            {
                if(m.Msg==0x0046&&!shaping&&m.LParam!=IntPtr.Zero)
                {
                    var p=(WindowPos)System.Runtime.InteropServices.Marshal.PtrToStructure(m.LParam,typeof(WindowPos));
                    // SWP_NOMOVE/SWP_NOSIZE are respected; never alter visibility.
                    Rect r;GetWindowRect(Handle,out r);
                    int h=(p.Flags&1)!=0?r.B-r.T:p.Height;
                    if(h>0)
                    {
                        var target=Target(h);
                        if((p.Flags&2)==0){p.X=target.X;p.Y=target.Y;}
                        if((p.Flags&1)==0)p.Width=target.Width;
                        System.Runtime.InteropServices.Marshal.StructureToPtr(p,m.LParam,false);
                    }
                }
                base.WndProc(ref m);
                if(m.Msg==0x0047){Shape();}
                if(m.Msg==0x0085||m.Msg==0x000F||m.Msg==0x0318){DrawBorder();}
            }
            public void Dispose()
            {
                if(Handle!=IntPtr.Zero)
                {
                    SetWindowRgn(Handle,IntPtr.Zero,false);
                    ReleaseHandle();
                }
            }
        }
        sealed class ComboChevron:Control
        {
            readonly ComboBox owner;
            ComboPopupChrome popup;
            bool hover;
            public ComboChevron(ComboBox box)
            {
                owner=box;SetStyle(ControlStyles.UserPaint|ControlStyles.AllPaintingInWmPaint|ControlStyles.OptimizedDoubleBuffer|ControlStyles.ResizeRedraw,true);
                TabStop=false;Cursor=Cursors.Hand;AccessibleRole=AccessibleRole.None;
                owner.SelectedIndexChanged+=OwnerChanged;owner.EnabledChanged+=OwnerChanged;owner.FontChanged+=OwnerChanged;
                owner.GotFocus+=OwnerChanged;owner.LostFocus+=OwnerChanged;
                owner.DropDown+=Opened;owner.DropDownClosed+=Closed;
            }
            void OwnerChanged(object sender,EventArgs e){if(!IsDisposed){Cursor=owner.Enabled?Cursors.Hand:Cursors.Default;Invalidate();}}
            void Opened(object sender,EventArgs e)
            {
                if(SystemInformation.HighContrast)return;
                if(popup!=null)popup.Dispose();
                popup=new ComboPopupChrome(owner);
                if(IsHandleCreated)BeginInvoke((Action)delegate{if(popup!=null)popup.Align();});
                Invalidate();
            }
            void Closed(object sender,EventArgs e)
            {
                if(popup!=null){popup.Dispose();popup=null;}
                Invalidate();
            }
            protected override void OnMouseEnter(EventArgs e){base.OnMouseEnter(e);hover=true;Invalidate();}
            protected override void OnMouseLeave(EventArgs e){base.OnMouseLeave(e);hover=false;Invalidate();}
            protected override void OnClick(EventArgs e)
            {
                base.OnClick(e);
                if(owner.Enabled)
                {
                    if(owner.FindForm()!=null&&owner.FindForm().ContainsFocus)owner.Focus();
                    owner.DroppedDown=!owner.DroppedDown;
                }
            }
            protected override void OnPaint(PaintEventArgs e)
            {
                var g=e.Graphics;g.Clear(BackgroundOf(Parent==null?null:Parent.Parent));g.SmoothingMode=SmoothingMode.AntiAlias;
                float u=UiScale,x=Width-13f*u,y=Height/2f;
                var r=new RectangleF(.8f*u,.8f*u,Math.Max(1,Width-2.6f*u),Math.Max(1,Height-2.6f*u));
                bool active=owner.Enabled&&(owner.DroppedDown||owner.Focused);
                using(var path=Rounded(r,6f*u))
                using(var fill=new SolidBrush(FieldBg))
                using(var border=new Pen(active?Tone(110,155):hover?Tone(186,99):Tone(217,67),(active?1.5f:1f)*u))
                {g.FillPath(fill,path);g.DrawPath(border,path);}
                int displayed=DisplaySelection(owner);
                var text=displayed>=0&&displayed<owner.Items.Count?owner.Items[displayed].ToString():owner.Text;
                TextRenderer.DrawText(g,text,owner.Font,new Rectangle(Px(9),0,Math.Max(1,Width-Px(34)),Height),owner.Enabled?Ink:Muted,
                    TextFormatFlags.Left|TextFormatFlags.VerticalCenter|TextFormatFlags.SingleLine|TextFormatFlags.EndEllipsis);
                float sign=owner.DroppedDown?-1f:1f;
                using(var pen=new Pen(owner.Enabled?Muted:Tone(190,105),1.4f*u))
                {pen.StartCap=LineCap.Round;pen.EndCap=LineCap.Round;pen.LineJoin=LineJoin.Round;g.DrawLines(pen,new[]{new PointF(x-3.5f*u,y-1.5f*u*sign),new PointF(x,y+2f*u*sign),new PointF(x+3.5f*u,y-1.5f*u*sign)});}
            }
            protected override void Dispose(bool disposing)
            {
                if(disposing&&owner!=null)
                {
                    if(popup!=null){popup.Dispose();popup=null;}
                    owner.SelectedIndexChanged-=OwnerChanged;owner.EnabledChanged-=OwnerChanged;owner.FontChanged-=OwnerChanged;
                    owner.GotFocus-=OwnerChanged;owner.LostFocus-=OwnerChanged;
                    owner.DropDown-=Opened;owner.DropDownClosed-=Closed;
                }
                base.Dispose(disposing);
            }
        }
        sealed class FieldFrame : Panel
        {
            readonly Control inner;
            readonly ComboChevron chevron;
            bool placing;
            Label cue;
            public Control CueControl {get{return cue;}}
            public bool DropHover {get;set;}
            public FieldFrame(Control control,int rightInset)
            {
                inner=control;BackColor=FieldBg;DoubleBuffered=true;SetStyle(ControlStyles.ResizeRedraw,true);Dock=DockStyle.Fill;Size=LogicalSize(16,28);
                Margin=Pad(0,4,8,4);TabStop=false;
                inner.Dock=DockStyle.None;inner.Margin=Pad(0);inner.Anchor=AnchorStyles.Top|AnchorStyles.Left;
                Controls.Add(inner);
                if(control is ComboBox&&!SystemInformation.HighContrast)
                {
                    chevron=new ComboChevron((ComboBox)control);
                    Controls.Add(chevron);chevron.BringToFront();
                }
                inner.GotFocus+=delegate{RefreshCue();Invalidate();};inner.LostFocus+=delegate{RefreshCue();Invalidate();};inner.TextChanged+=delegate{RefreshCue();};
                Resize+=delegate{Place(rightInset);};inner.FontChanged+=delegate{Place(rightInset);};Click+=delegate{inner.Focus();};
                Place(rightInset);
            }
            public void SetCue(string text)
            {
                if(cue==null)
                {
                    cue=new Label();cue.Tag=PaintRole.Cue;ApplyRole(cue);cue.AutoSize=false;cue.TextAlign=ContentAlignment.MiddleLeft;cue.Font=inner.Font;cue.Margin=Pad(0);
                    cue.TabStop=false;cue.AccessibleRole=AccessibleRole.None;cue.Cursor=Cursors.IBeam;cue.Click+=delegate{inner.Focus();};
                    Controls.Add(cue);cue.BringToFront();
                }
                cue.Text=text;RefreshCue();
            }
            void RefreshCue()
            {
                if(cue==null)return;
                if(cue.Bounds!=inner.Bounds)cue.Bounds=inner.Bounds;
                bool show=String.IsNullOrEmpty(inner.Text)&&!inner.Focused;if(cue.Visible!=show)cue.Visible=show;
            }
            void Place(int rightInset)
            {
                if(placing)return;placing=true;
                try
                {
                    int h=inner.Height,w=Math.Max(1,ClientSize.Width-Px(9+rightInset));
                    var target=new Rectangle(Px(9),(Height-h)/2,w,h);
                    var combo=inner as ComboBox;
                    if(combo!=null&&!SystemInformation.HighContrast)
                    {
                        target=new Rectangle(Px(1),(Height-h)/2,Math.Max(1,ClientSize.Width-Px(2)),h);
                        if(combo.DropDownWidth!=ClientSize.Width&&ClientSize.Width>0)combo.DropDownWidth=ClientSize.Width;
                    }
                    if(inner.Bounds!=target)inner.Bounds=target;
                    UpdateComboTreatment();RefreshCue();
                }
                finally{placing=false;}
            }
            public void RefreshAppearance(){UpdateComboTreatment();RefreshCue();Invalidate();}
            void UpdateComboTreatment()
            {
                if(chevron==null)return;
                bool show=!SystemInformation.HighContrast;if(chevron.Visible!=show)chevron.Visible=show;
                var target=ClientRectangle;
                if(chevron.Bounds!=target)chevron.Bounds=target;
            }
            protected override void OnPaint(PaintEventArgs e)
            {
                base.OnPaint(e);e.Graphics.Clear(BackgroundOf(Parent));e.Graphics.SmoothingMode=SmoothingMode.AntiAlias;
                float u=UiScale;var r=new RectangleF(0.8f*u,0.8f*u,Math.Max(1,Width-2.6f*u),Math.Max(1,Height-2.6f*u));
                using(var p=Rounded(r,6f*u))
                using(var fill=new SolidBrush(FieldBg))
                using(var pen=new Pen(inner.Focused||DropHover?Tone(105,157):Tone(217,67),(inner.Focused||DropHover?1.5f:1f)*u))
                {e.Graphics.FillPath(fill,p);e.Graphics.DrawPath(pen,p);}
            }
        }
        Label TextLabel(string value,float size,FontStyle style,Color color)
        {
            var l=new Label();l.Text=value;l.Font=new Font(Font.FontFamily,size,style);
            Mark(l,color==Muted?PaintRole.TextMuted:PaintRole.TextInk);l.AutoSize=false;l.TextAlign=ContentAlignment.MiddleLeft;
            l.Margin=Pad(0);l.Dock=DockStyle.Fill;l.AutoEllipsis=true;
            return l;
        }
        // Every table in this workspace has fixed row/column assignments and
        // absolute/percentage tracks. Resolve them directly instead of laying
        // out the full WinForms AutoSize solver for each drag pixel.
        sealed class BufferedTable:TableLayoutPanel
        {
            bool arranging;
            public BufferedTable(){DoubleBuffered=true;SetStyle(ControlStyles.OptimizedDoubleBuffer|ControlStyles.ResizeRedraw,true);}
            int[] Tracks(int count,int extent,bool rows)
            {
                var sizes=new int[count];var weights=new float[count];float totalWeight=0;int absolute=0;
                for(int i=0;i<count;i++)
                {
                    SizeType kind;float value;
                    if(rows&&i<RowStyles.Count){kind=RowStyles[i].SizeType;value=RowStyles[i].Height;}
                    else if(!rows&&i<ColumnStyles.Count){kind=ColumnStyles[i].SizeType;value=ColumnStyles[i].Width;}
                    else {kind=SizeType.Percent;value=1;}
                    if(kind==SizeType.Absolute){sizes[i]=Math.Max(0,(int)Math.Round(value));absolute+=sizes[i];}
                    else {weights[i]=kind==SizeType.Percent?Math.Max(0,value):1;totalWeight+=weights[i];}
                }
                int free=Math.Max(0,extent-absolute),used=0;float prefix=0;
                for(int i=0;i<count;i++)if(weights[i]>0)
                {
                    prefix+=weights[i];int to=(int)Math.Round(free*prefix/Math.Max(1f,totalWeight));sizes[i]=Math.Max(0,to-used);used=to;
                }
                return sizes;
            }
            protected override void OnLayout(LayoutEventArgs e)
            {
                if(arranging||ColumnCount<1||RowCount<1)return;
                arranging=true;
                try
                {
                    var area=DisplayRectangle;
                    var widths=Tracks(ColumnCount,area.Width,false);var heights=Tracks(RowCount,area.Height,true);
                    var xs=new int[widths.Length+1];var ys=new int[heights.Length+1];xs[0]=area.X;ys[0]=area.Y;
                    for(int i=0;i<widths.Length;i++)xs[i+1]=xs[i]+widths[i];
                    for(int i=0;i<heights.Length;i++)ys[i+1]=ys[i]+heights[i];
                    foreach(Control child in Controls)
                    {
                        int col=GetColumn(child),row=GetRow(child);if(col<0||row<0||col>=ColumnCount||row>=RowCount)continue;
                        int endX=Math.Min(ColumnCount,col+GetColumnSpan(child)),endY=Math.Min(RowCount,row+GetRowSpan(child));
                        var m=child.Margin;
                        var cell=new Rectangle(xs[col]+m.Left,ys[row]+m.Top,Math.Max(0,xs[endX]-xs[col]-m.Horizontal),Math.Max(0,ys[endY]-ys[row]-m.Vertical));
                        if(child.Dock!=DockStyle.Fill)
                        {
                            int width=Math.Min(cell.Width,child.Width),height=Math.Min(cell.Height,child.Height);
                            if(child.Dock==DockStyle.Top||child.Dock==DockStyle.Bottom)width=cell.Width;
                            if(child.Dock==DockStyle.Left||child.Dock==DockStyle.Right)height=cell.Height;
                            if(child.Dock==DockStyle.Bottom)cell.Y=cell.Bottom-height;
                            if(child.Dock==DockStyle.Right)cell.X=cell.Right-width;
                            if(child.Dock==DockStyle.None)
                            {
                                bool l=(child.Anchor&AnchorStyles.Left)!=0,r=(child.Anchor&AnchorStyles.Right)!=0,t=(child.Anchor&AnchorStyles.Top)!=0,b=(child.Anchor&AnchorStyles.Bottom)!=0;
                                if(l&&r)width=cell.Width;else if(r)cell.X=cell.Right-width;else if(!l)cell.X+=(cell.Width-width)/2;
                                if(t&&b)height=cell.Height;else if(b)cell.Y=cell.Bottom-height;else if(!t)cell.Y+=(cell.Height-height)/2;
                            }
                            cell.Width=width;cell.Height=height;
                        }
                        if(child.Bounds!=cell)child.Bounds=cell;
                    }
                }
                finally{arranging=false;}
            }
        }
        TableLayoutPanel LayoutTable(int cols,int rows)
        {
            var t=new BufferedTable();t.ColumnCount=cols;t.RowCount=rows;
            t.Dock=DockStyle.Fill;t.Margin=Pad(0);t.Padding=Pad(0);
            t.GrowStyle=TableLayoutPanelGrowStyle.FixedSize;t.BackColor=Color.Empty;t.AutoSize=false;
            if(rows==1)t.RowStyles.Add(new RowStyle(SizeType.Percent,100));
            return t;
        }
        SectionBand SectionAt(TableLayoutPanel root,int row)
        {
            var section=new SectionBand();section.Dock=DockStyle.Fill;section.Margin=Pad(0);
            root.Controls.Add(section,0,row);return section;
        }
        void StyleButton(Button button,string text,bool primary=false,bool quiet=false)
        {
            button.Text=text;button.AccessibleName=text;
            button.Font=new Font(Font.FontFamily,10F,primary?FontStyle.Bold:FontStyle.Regular);
            button.Dock=DockStyle.Fill;button.Margin=Pad(3,1,0,1);
            var motion=(MotionButton)button;motion.Primary=primary;motion.Filled=!primary&&!quiet;
            button.BackColor=Canvas;button.ForeColor=Ink;button.Cursor=button.Enabled?Cursors.Hand:Cursors.Default;
        }
        void SetPathCue(TextBox box,string cue)
        {
            var frame=box.Parent as FieldFrame;if(frame!=null)frame.SetCue(cue);
        }
        FieldFrame StylePathBox(TextBox box,string accessible)
        {
            Mark(box,PaintRole.Field);box.BorderStyle=BorderStyle.None;
            box.Font=new Font(Font.FontFamily,10F);box.AccessibleName=accessible;
            return new FieldFrame(box,8);
        }
        FieldFrame StyleCombo(ComboBox box,string accessible)
        {
            box.DropDownStyle=ComboBoxStyle.DropDownList;box.FlatStyle=FlatStyle.Flat;
            Mark(box,PaintRole.Field);box.Font=new Font(Font.FontFamily,10F);
            box.AccessibleName=accessible;box.IntegralHeight=true;
            box.DrawMode=DrawMode.OwnerDrawFixed;box.ItemHeight=Px(29);
            box.DrawItem+=delegate(object sender,DrawItemEventArgs e){
                if(e.Index<0)return;
                bool edit=(e.State&DrawItemState.ComboBoxEdit)!=0;
                bool selected=(e.State&DrawItemState.Selected)!=0&&!edit;
                bool hc=SystemInformation.HighContrast;
                Color bg=hc?(selected?SystemColors.Highlight:SystemColors.Window):(edit?FieldBg:PopupBg);
                Color color=hc?(selected?SystemColors.HighlightText:SystemColors.WindowText):(box.Enabled?Ink:Muted);
                var g=e.Graphics;using(var brush=new SolidBrush(bg))g.FillRectangle(brush,e.Bounds);
                var workspace=box as WorkspaceComboBox;bool current=e.Index==(workspace==null?box.SelectedIndex:workspace.PopupMarkerIndex);
                if(!hc&&!edit)
                {
                    g.SmoothingMode=SmoothingMode.AntiAlias;
                    if(selected)
                    {
                        var pill=new RectangleF(e.Bounds.X+Px(4),e.Bounds.Y+Px(2),Math.Max(1,e.Bounds.Width-Px(8)),Math.Max(1,e.Bounds.Height-Px(4)));
                        using(var path=Rounded(pill,5*UiScale))
                        using(var fill=new SolidBrush(Tone(236,62)))g.FillPath(fill,path);
                    }
                    if(current)
                    {
                        float u=UiScale,x=e.Bounds.Right-Px(15),y=e.Bounds.Y+e.Bounds.Height/2f;
                        using(var pen=new Pen(Ink,1.7f*u))
                        {pen.StartCap=LineCap.Round;pen.EndCap=LineCap.Round;pen.LineJoin=LineJoin.Round;g.DrawLines(pen,new[]{new PointF(x-5*u,y),new PointF(x-1.7f*u,y+3.1f*u),new PointF(x+4.7f*u,y-3.4f*u)});}
                    }
                }
                int inset=hc||edit?Px(3):Px(11),reserve=hc||edit?2*inset:Px(34);
                var r=new Rectangle(e.Bounds.X+inset,e.Bounds.Y,Math.Max(1,e.Bounds.Width-reserve),e.Bounds.Height);
                TextRenderer.DrawText(g,box.Items[e.Index].ToString(),box.Font,r,color,
                    TextFormatFlags.Left|TextFormatFlags.VerticalCenter|TextFormatFlags.SingleLine|TextFormatFlags.EndEllipsis);
                if(!edit&&hc)e.DrawFocusRectangle();
            };
            return new FieldFrame(box,5);
        }
        // A compact professional workspace: a persistent task inspector,
        // independently resizable activity pane, and a single trailing primary action.
        [System.Runtime.InteropServices.DllImport("user32.dll")] static extern bool DestroyIcon(IntPtr hIcon);
        static Icon MakeWindowIcon()
        {
            using(var bitmap=new Bitmap(Px(32),Px(32),System.Drawing.Imaging.PixelFormat.Format32bppArgb))
            {
                using(var g=Graphics.FromImage(bitmap))
                {
                    g.Clear(Color.Transparent);g.SmoothingMode=SmoothingMode.AntiAlias;g.ScaleTransform(UiScale,UiScale);
                    using(var path=Rounded(new RectangleF(1,1,30,30),8))
                    using(var fill=new SolidBrush(Color.FromArgb(24,24,24)))g.FillPath(fill,path);
                    using(var pen=new Pen(Color.White,2.4f))
                    {
                        pen.StartCap=LineCap.Round;pen.EndCap=LineCap.Round;
                        float[] lengths={6,13,21,13,6};
                        for(int i=0;i<5;i++)g.DrawLine(pen,6.5f+4.75f*i,16-lengths[i]/2,6.5f+4.75f*i,16+lengths[i]/2);
                    }
                }
                var handle=bitmap.GetHicon();
                try { using(var original=Icon.FromHandle(handle))return (Icon)original.Clone(); }
                finally { DestroyIcon(handle); }
            }
        }
        sealed class EdgeBand:Panel
        {
            readonly bool top;
            public EdgeBand(Color color,bool topEdge) {top=topEdge;Tag=color==ToolbarBg?PaintRole.Toolbar:color==InspectorBg?PaintRole.Inspector:PaintRole.Surface;ApplyRole(this);DoubleBuffered=true;Margin=Pad(0);Dock=DockStyle.Fill;}
            protected override void OnPaint(PaintEventArgs e)
            {
                base.OnPaint(e);using(var p=new Pen(Line))e.Graphics.DrawLine(p,0,top?0:Height-1,Width-1,top?0:Height-1);
            }
        }
        // A busy indicator intentionally has no percentage. It reflects the
        // existing UI operation state, not guessed progress from elapsed time.
        [System.Runtime.InteropServices.DllImport("user32.dll",EntryPoint="SendMessageW")]
        static extern IntPtr SendNumeric(IntPtr hwnd,uint msg,IntPtr wParam,IntPtr lParam);
        sealed class LogTextBox:TextBox
        {
            int wheelRemainder;
            public event EventHandler ViewChanged;
            void NotifyView(){var h=ViewChanged;if(h!=null)h(this,EventArgs.Empty);}
            public int VisualLineCount {get{return IsHandleCreated?Math.Max(1,SendNumeric(Handle,0x00BA,IntPtr.Zero,IntPtr.Zero).ToInt32()):1;}}
            public int FirstVisibleLine {get{return IsHandleCreated?Math.Max(0,SendNumeric(Handle,0x00CE,IntPtr.Zero,IntPtr.Zero).ToInt32()):0;}}
            public int VisibleLines {get{return Math.Max(1,(ClientSize.Height-2)/Math.Max(1,Font.Height));}}
            public int LastFirstLine {get{return Math.Max(0,VisualLineCount-VisibleLines);}}
            public void ScrollToLine(int line)
            {
                if(!IsHandleCreated)return;
                int target=Math.Max(0,Math.Min(LastFirstLine,line)),delta=target-FirstVisibleLine;
                if(delta!=0)SendNumeric(Handle,0x00B6,IntPtr.Zero,new IntPtr(delta));
                NotifyView();
            }
            public void ScrollWheel(int delta)
            {
                wheelRemainder+=delta;int steps=wheelRemainder/120;wheelRemainder%=120;
                int lines=SystemInformation.MouseWheelScrollLines;
                if(lines<0)lines=VisibleLines;
                if(steps!=0&&lines>0)ScrollToLine(FirstVisibleLine-steps*lines);
            }
            protected override void OnTextChanged(EventArgs e){base.OnTextChanged(e);NotifyView();}
            protected override void OnSizeChanged(EventArgs e){base.OnSizeChanged(e);NotifyView();}
            protected override void WndProc(ref Message m)
            {
                if(m.Msg==0x020A)
                {
                    ScrollWheel(unchecked((short)(m.WParam.ToInt64()>>16)));m.Result=IntPtr.Zero;return;
                }
                base.WndProc(ref m);
                if(m.Msg==0x00B7||m.Msg==0x0115||m.Msg==0x0100||m.Msg==0x0101||m.Msg==0x0202)NotifyView();
            }
        }
        sealed class LogScrollBar:Control
        {
            readonly LogTextBox log;
            bool dragging;
            float offset;
            public LogScrollBar(LogTextBox target)
            {
                log=target;TabStop=false;AccessibleRole=AccessibleRole.ScrollBar;AccessibleName="滚动运行日志";
                SetStyle(ControlStyles.UserPaint|ControlStyles.AllPaintingInWmPaint|ControlStyles.OptimizedDoubleBuffer|ControlStyles.ResizeRedraw,true);
                log.ViewChanged+=OnView;Cursor=Cursors.Default;
            }
            void OnView(object sender,EventArgs e){if(!IsDisposed)Invalidate();}
            RectangleF Track {get{return new RectangleF((Width-5*UiScale)/2f,3*UiScale,5*UiScale,Math.Max(1,Height-6*UiScale));}}
            RectangleF Thumb
            {
                get
                {
                    int count=log.VisualLineCount,visible=log.VisibleLines,last=Math.Max(0,count-visible);
                    if(last<=0)return RectangleF.Empty;
                    var track=Track;float size=Math.Min(track.Height,Math.Max(Px(19),track.Height*visible/(float)Math.Max(1,count)));
                    float y=track.Y+(track.Height-size)*Math.Min(1f,log.FirstVisibleLine/(float)last);
                    return new RectangleF(track.X,y,track.Width,size);
                }
            }
            protected override void OnPaint(PaintEventArgs e)
            {
                var g=e.Graphics;g.Clear(ConsoleBg);g.SmoothingMode=SmoothingMode.AntiAlias;
                var thumb=Thumb;if(thumb.IsEmpty)return;
                using(var path=Rounded(Track,2.5f*UiScale))using(var fill=new SolidBrush(SystemInformation.HighContrast?SystemColors.ControlLight:Tone(236,40)))g.FillPath(fill,path);
                using(var path=Rounded(thumb,2.5f*UiScale))using(var fill=new SolidBrush(SystemInformation.HighContrast?SystemColors.Highlight:Tone(158,112)))g.FillPath(fill,path);
            }
            void MoveThumb(float y)
            {
                var thumb=Thumb;var track=Track;
                if(thumb.IsEmpty||track.Height<=thumb.Height)return;
                float ratio=(y-track.Top-offset)/(track.Height-thumb.Height);
                log.ScrollToLine((int)Math.Round(Math.Max(0f,Math.Min(1f,ratio))*log.LastFirstLine));
            }
            protected override void OnMouseDown(MouseEventArgs e)
            {
                base.OnMouseDown(e);if(e.Button!=MouseButtons.Left||Thumb.IsEmpty)return;
                var thumb=Thumb;offset=e.Y>=thumb.Top&&e.Y<=thumb.Bottom?e.Y-thumb.Top:thumb.Height/2;
                dragging=true;Capture=true;MoveThumb(e.Y);
            }
            protected override void OnMouseMove(MouseEventArgs e){base.OnMouseMove(e);if(dragging)MoveThumb(e.Y);}
            protected override void OnMouseUp(MouseEventArgs e){dragging=false;Capture=false;base.OnMouseUp(e);}
            protected override void OnMouseCaptureChanged(EventArgs e){if(!Capture)dragging=false;base.OnMouseCaptureChanged(e);}
            protected override void OnMouseWheel(MouseEventArgs e){log.ScrollWheel(e.Delta);}
            protected override void Dispose(bool disposing){if(disposing&&log!=null)log.ViewChanged-=OnView;base.Dispose(disposing);}
        }
        sealed class BusyLine:Control
        {
            readonly FrameTimer marquee;
            readonly Stopwatch time=new Stopwatch();
            public bool Active {get;private set;}
            public BusyLine()
            {
                SetStyle(ControlStyles.UserPaint|ControlStyles.AllPaintingInWmPaint|ControlStyles.OptimizedDoubleBuffer|ControlStyles.ResizeRedraw,true);
                AccessibleName="运行中，进度未确定";AccessibleRole=AccessibleRole.ProgressBar;TabStop=false;
                marquee=new FrameTimer(this,false);marquee.Interval=16;marquee.Tick+=delegate{Invalidate();};
                Visible=false;
            }
            public void SetActive(bool active)
            {
                if(IsDisposed||Disposing)return;
                if(Active==active){SyncTimer();return;}
                Active=active;Visible=active;SyncTimer();Invalidate();
            }
            void SyncTimer()
            {
                if(marquee==null||IsDisposed||Disposing)return;
                if(Active&&Visible&&SystemInformation.IsMenuAnimationEnabled&&!SystemInformation.HighContrast)
                {if(!marquee.Enabled){time.Restart();marquee.Start();}}
                else {marquee.Stop();time.Stop();}
            }
            protected override void OnVisibleChanged(EventArgs e){base.OnVisibleChanged(e);SyncTimer();}
            protected override void OnPaint(PaintEventArgs e)
            {
                var g=e.Graphics;g.Clear(BackgroundOf(Parent));
                if(!Active)return;
                g.SmoothingMode=SmoothingMode.AntiAlias;
                float u=UiScale;
                var track=new RectangleF(1,(Height-4*u)/2f,Math.Max(1,Width-2),4*u);
                using(var path=Rounded(track,2*u))using(var fill=new SolidBrush(SystemInformation.HighContrast?SystemColors.ControlLight:Tone(222,71)))g.FillPath(fill,path);
                float segment=Math.Max(5f,track.Width*.30f);
                float t=marquee.Enabled?(float)((time.Elapsed.TotalMilliseconds%1250)/1250):.5f;
                float x=track.X+(track.Width-segment)*(t<.5f?t*2f:(1f-t)*2f);
                using(var path=Rounded(new RectangleF(x,track.Y,segment,track.Height),2*u))
                using(var fill=new SolidBrush(SystemInformation.HighContrast?SystemColors.Highlight:Tone(86,194)))g.FillPath(fill,path);
            }
            protected override void Dispose(bool disposing){if(disposing&&marquee!=null){marquee.Stop();marquee.Dispose();}base.Dispose(disposing);}
        }
        sealed class WorkbenchSplit:SplitContainer
        {
            protected override void OnPaint(PaintEventArgs e)
            {
                base.OnPaint(e);
                var r=SplitterRectangle;
                using(var p=new Pen(Line))e.Graphics.DrawLine(p,r.X+r.Width/2,r.Top,r.X+r.Width/2,r.Bottom-1);
            }
        }
        TableLayoutPanel VerticalRows(params int[] heights)
        {
            var t=LayoutTable(1,heights.Length+1);t.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));
            foreach(int h in heights)t.RowStyles.Add(new RowStyle(SizeType.Absolute,Px(h)));
            t.RowStyles.Add(new RowStyle(SizeType.Percent,100));return t;
        }
        Panel Rule(Color background)
        {
            var p=new EdgeBand(background,false);p.Margin=Pad(0,5,0,5);p.Padding=Pad(0);return p;
        }
        string SelectedText(ComboBox box){return box.SelectedItem==null?"":box.SelectedItem.ToString();}
        string CurrentJobOptions()
        {
            var text=new StringBuilder("NextGen");
            text.Append("  ·  "+SelectedText(outputFormatBox));
            text.Append("  ·  "+SelectedText(outputModeBox));

            return text.ToString();
        }
        static string ShortSource(string path)
        {
            if(String.IsNullOrWhiteSpace(path))return "尚未选择音频";
            var clean=path.Trim().TrimEnd('\\','/');
            int slash=Math.Max(clean.LastIndexOf('\\'),clean.LastIndexOf('/'));
            return slash>=0?clean.Substring(slash+1):clean;
        }
        void UpdateElapsed()
        {
            if(jobTimeLabel==null)return;
            if(jobPhase==JobPhase.Draft){jobTimeLabel.Text="—";return;}
            var elapsed=jobClock.Elapsed;long seconds=(long)elapsed.TotalSeconds;
            jobTimeLabel.Text=String.Format("{0:00}:{1:00}",seconds/60,seconds%60);
        }
        void RefreshJobPresentation()
        {
            if(jobHeading==null)return;
            bool draft=jobPhase==JobPhase.Draft;
            string source=draft?InputDetails(CurrentInputPaths()):jobSourceDetails;
            string destination=draft?outputBox.Text.Trim():jobOutput;
            string options=draft?CurrentJobOptions():jobOptions;
            jobHeading.Text=jobPhase==JobPhase.Completed||jobPhase==JobPhase.Failed?"上次任务":"当前任务";
            jobStateLabel.Text=jobPhase==JobPhase.Running?"正在处理":jobPhase==JobPhase.Completed?"处理结束":jobPhase==JobPhase.Failed?"处理失败":"尚未开始";
            Mark(jobStateLabel,draft?PaintRole.TextMuted:PaintRole.TextInk);
            jobNameLabel.Text=draft?InputTitle(CurrentInputPaths()):jobInput;
            jobOptionsLabel.Text=options;
            jobDestinationLabel.Text=String.IsNullOrWhiteSpace(destination)?"保存位置尚未设置":"保存至  "+destination;
            if(uiToolTip!=null)
            {
                uiToolTip.SetToolTip(jobNameLabel,source);
                uiToolTip.SetToolTip(jobOptionsLabel,options);
                uiToolTip.SetToolTip(jobDestinationLabel,destination);
            }
            UpdateElapsed();
        }
        void BeginJobPresentation()
        {
            var paths=CurrentInputPaths();
            jobInput=InputTitle(paths);jobSourceDetails=InputDetails(paths);jobOutput=outputBox.Text.Trim();jobOptions=CurrentJobOptions();
            jobPhase=JobPhase.Running;jobClock.Restart();jobTimer.Start();RefreshJobPresentation();
        }
        void EndJobPresentation(bool completed)
        {
            if(jobPhase!=JobPhase.Running)return;
            jobTimer.Stop();jobClock.Stop();jobPhase=completed?JobPhase.Completed:JobPhase.Failed;RefreshJobPresentation();
        }
        static readonly HashSet<string> SupportedAudioPaths=new HashSet<string>(new[]{".wav",".flac",".mp3",".m4a",".aac",".ogg",".opus",".wma"},StringComparer.OrdinalIgnoreCase);
        static string[] NormalizeInputSelection(IEnumerable<string> raw)
        {
            if(raw==null)return null;
            var result=new List<string>();var seen=new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            try
            {
                foreach(string path in raw)
                {
                    if(String.IsNullOrWhiteSpace(path)||path.IndexOfAny(new[]{'\r','\n'})>=0)return null;
                    string full=Path.GetFullPath(path);
                    if(!Directory.Exists(full)&&(!File.Exists(full)||!SupportedAudioPaths.Contains(Path.GetExtension(full))))return null;
                    if(seen.Add(full))result.Add(full);
                }
            }
            catch(ArgumentException){return null;}
            catch(IOException){return null;}
            catch(NotSupportedException){return null;}
            if(result.Count==0)return null;
            if(result.Count>1)foreach(var path in result)if(Directory.Exists(path))return null;
            return result.ToArray();
        }
        string[] CurrentInputPaths()
        {
            if(pickedInputs!=null)return (string[])pickedInputs.Clone();
            string text=inputBox.Text.Trim();
            return String.IsNullOrWhiteSpace(text)?new string[0]:new[]{text};
        }
        static string InputTitle(string[] paths)
        {
            if(paths==null||paths.Length==0)return "尚未选择音频";
            if(paths.Length==1)return ShortSource(paths[0]);
            return paths.Length+" 条音频";
        }
        static string InputDetails(string[] paths)
        {
            if(paths==null||paths.Length==0)return "";
            if(paths.Length==1)return paths[0];
            var text=new StringBuilder();
            int shown=Math.Min(12,paths.Length);
            for(int i=0;i<shown;i++){if(i>0)text.AppendLine();text.Append(paths[i]);}
            if(shown<paths.Length)text.AppendLine().Append("另有 "+(paths.Length-shown)+" 条");
            return text.ToString();
        }
        static string[] DroppedInputs(IDataObject data)
        {
            if(data==null||!data.GetDataPresent(DataFormats.FileDrop))return null;
            return NormalizeInputSelection(data.GetData(DataFormats.FileDrop) as string[]);
        }
        bool ApplySelectedInputs(IEnumerable<string> paths)
        {
            var input=NormalizeInputSelection(paths);if(input==null)return false;
            bool updateDefault=String.IsNullOrWhiteSpace(outputBox.Text)||String.Equals(outputBox.Text.Trim(),autoOutputPath,StringComparison.OrdinalIgnoreCase);
            pickedInputs=input;
            applyingInputSelection=true;
            try {inputBox.Text=input.Length==1?input[0]:("已选择 "+input.Length+" 条音频 · "+Path.GetFileName(input[0])+" 等");}
            finally{applyingInputSelection=false;}
            if(updateDefault)
            {
                var parent=Directory.Exists(input[0])?input[0]:Path.GetDirectoryName(input[0]);
                autoOutputPath=Path.Combine(parent,"_ASMR_processed");
                outputBox.Text=autoOutputPath;
            }
            if(uiToolTip!=null)uiToolTip.SetToolTip(inputBox,InputDetails(input));
            RefreshJobPresentation();
            return true;
        }
        void SetDropHover(FieldFrame frame,bool value)
        {
            if(frame.DropHover==value)return;frame.DropHover=value;frame.Invalidate();
        }
        void BindInputDropTree(Control target,FieldFrame frame)
        {
            target.AllowDrop=true;
            target.DragEnter+=delegate(object sender,DragEventArgs e){
                bool accepted=(e.AllowedEffect&DragDropEffects.Copy)!=0&&DroppedInputs(e.Data)!=null;
                e.Effect=accepted?DragDropEffects.Copy:DragDropEffects.None;SetDropHover(frame,accepted);
            };
            target.DragOver+=delegate(object sender,DragEventArgs e){
                // DragEnter validated the file list; no repeated disk checks for
                // every mouse move. Native OLE re-enters when the target changes.
                e.Effect=frame.DropHover&&(e.AllowedEffect&DragDropEffects.Copy)!=0?DragDropEffects.Copy:DragDropEffects.None;
            };
            target.DragLeave+=delegate{SetDropHover(frame,false);};
            target.DragDrop+=delegate(object sender,DragEventArgs e){
                SetDropHover(frame,false);var paths=DroppedInputs(e.Data);
                if(paths!=null&&(e.AllowedEffect&DragDropEffects.Copy)!=0){ApplySelectedInputs(paths);e.Effect=DragDropEffects.Copy;}
                else e.Effect=DragDropEffects.None;
            };
            foreach(Control child in target.Controls)BindInputDropTree(child,frame);
        }
        void BuildModernLayout()
        {
            var root=LayoutTable(1,3);Mark(root,PaintRole.Surface);
            root.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));
            root.RowStyles.Add(new RowStyle(SizeType.Absolute,Px(61)));
            root.RowStyles.Add(new RowStyle(SizeType.Percent,100));
            root.RowStyles.Add(new RowStyle(SizeType.Absolute,Px(68)));Controls.Add(root);

            var header=new EdgeBand(ToolbarBg,false);header.Padding=Pad(24,8,24,7);root.Controls.Add(header,0,0);
            var ht=LayoutTable(3,1);ht.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));ht.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute,Px(164)));ht.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute,Px(106)));header.Controls.Add(ht);
            var title=TextLabel("ASMR Auto Trimmer",17.5F,FontStyle.Regular,Ink);title.Font=new Font("Segoe UI Semibold",17.5F,FontStyle.Regular);ht.Controls.Add(title,0,0);
            var local=TextLabel("本地处理  ·  v"+AppVersion,9.5F,FontStyle.Regular,Muted);local.TextAlign=ContentAlignment.MiddleRight;local.Margin=Pad(0,0,15,0);ht.Controls.Add(local,1,0);
            StyleButton(themeButton,DarkTheme?"浅色外观":"深色外观",false,true);themeButton.Margin=Pad(3,3,0,3);themeButton.Enabled=!SystemInformation.HighContrast;themeButton.Click+=delegate{ToggleTheme();};ht.Controls.Add(themeButton,2,0);

            var split=new WorkbenchSplit();
            split.Dock=DockStyle.Fill;split.Margin=Pad(0);Mark(split,PaintRole.Toolbar);split.Orientation=Orientation.Vertical;
            split.Size=new Size(ClientSize.Width,Math.Max(1,ClientSize.Height-Px(129)));split.SplitterWidth=Px(5);
            split.Panel1MinSize=Px(348);split.Panel2MinSize=Px(320);split.SplitterDistance=Px(425);split.FixedPanel=FixedPanel.Panel1;
            Mark(split.Panel1,PaintRole.Inspector);Mark(split.Panel2,PaintRole.Surface);split.Panel1.Padding=Pad(22,17,22,16);split.Panel2.Padding=Pad(25,17,25,16);
            root.Controls.Add(split,0,1);

            var left=VerticalRows(37,23,40,40,24,40,16,34,41,41);
            split.Panel1.Controls.Add(left);Mark(left,PaintRole.Inspector);
            left.Controls.Add(TextLabel("剪辑任务",13.5F,FontStyle.Bold,Ink),0,0);
            left.Controls.Add(TextLabel("源音频",9.5F,FontStyle.Regular,Muted),0,1);
            var inf=StylePathBox(inputBox,"输入音频路径");SetPathCue(inputBox,"拖入窗口，或选择一条或多条音频");inf.Margin=Pad(0,2,0,3);left.Controls.Add(inf,0,2);
            var fileBtn=new MotionButton();StyleButton(fileBtn,"选择音频",false,true);fileBtn.Margin=Pad(0,1,0,1);fileBtn.Click+=delegate{PickFile();};left.Controls.Add(fileBtn,0,3);
            left.Controls.Add(TextLabel("保存至",9.5F,FontStyle.Regular,Muted),0,4);
            var saveRow=LayoutTable(2,1);saveRow.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));saveRow.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute,Px(88)));left.Controls.Add(saveRow,0,5);
            var outf=StylePathBox(outputBox,"输出目录");SetPathCue(outputBox,"选择保存目录");outf.Margin=Pad(0,3,4,3);saveRow.Controls.Add(outf,0,0);
            var outBtn=new MotionButton();StyleButton(outBtn,"浏览目录",false,true);outBtn.Margin=Pad(1,1,0,1);outBtn.Click+=delegate{PickOutput();};saveRow.Controls.Add(outBtn,1,0);
            left.Controls.Add(Rule(InspectorBg),0,6);
            left.Controls.Add(TextLabel("剪辑设置",12F,FontStyle.Bold,Ink),0,7);
            var config=LayoutTable(2,2);config.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute,Px(105)));config.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));
            for(int i=0;i<2;i++)config.RowStyles.Add(new RowStyle(SizeType.Absolute,Px(41)));
            left.Controls.Add(config,0,8);left.SetRowSpan(config,2);
            config.Controls.Add(TextLabel("输出方式",10F,FontStyle.Regular,Ink),0,0);
            var lf=StyleCombo(outputModeBox,"输出方式");lf.Margin=Pad(0,3,0,3);
            outputModeBox.Items.Add("单轨（默认）");outputModeBox.Items.Add("合并专辑 FLAC");outputModeBox.Items.Add("单轨 + 合并专辑");outputModeBox.SelectedIndex=0;config.Controls.Add(lf,1,0);
            config.Controls.Add(TextLabel("NextGen 格式",9.3F,FontStyle.Regular,Ink),0,1);
            var ff=StyleCombo(outputFormatBox,"NextGen 格式");ff.Margin=Pad(0,3,0,3);
            outputFormatBox.Items.Add("FLAC");outputFormatBox.Items.Add("WAV");outputFormatBox.Items.Add("M4A");outputFormatBox.Items.Add("MP3");outputFormatBox.SelectedIndex=0;config.Controls.Add(ff,1,1);

            // Real task presentation sits above the unmodified runtime log.
            // The activity area remains useful before and after execution.
            var activity=LayoutTable(1,10);activity.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));
            foreach(int height in new[]{28,41,27,29,14,29})activity.RowStyles.Add(new RowStyle(SizeType.Absolute,Px(height)));
            activity.RowStyles.Add(new RowStyle(SizeType.Percent,100));
            activity.RowStyles.Add(new RowStyle(SizeType.Absolute,Px(17)));activity.RowStyles.Add(new RowStyle(SizeType.Absolute,Px(31)));activity.RowStyles.Add(new RowStyle(SizeType.Absolute,Px(47)));
            split.Panel2.Controls.Add(activity);
            var taskHeader=LayoutTable(2,1);taskHeader.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));taskHeader.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute,Px(108)));activity.Controls.Add(taskHeader,0,0);
            jobHeading=TextLabel("当前任务",11.5F,FontStyle.Bold,Ink);taskHeader.Controls.Add(jobHeading,0,0);
            jobStateLabel=TextLabel("尚未开始",9.5F,FontStyle.Regular,Muted);jobStateLabel.TextAlign=ContentAlignment.MiddleRight;taskHeader.Controls.Add(jobStateLabel,1,0);
            var titleRow=LayoutTable(2,1);titleRow.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));titleRow.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute,Px(91)));activity.Controls.Add(titleRow,0,1);
            jobNameLabel=TextLabel("尚未选择音频",15.5F,FontStyle.Bold,Ink);titleRow.Controls.Add(jobNameLabel,0,0);
            jobTimeLabel=TextLabel("—",15.5F,FontStyle.Regular,Muted);jobTimeLabel.Font=new Font("Segoe UI",15.5F);jobTimeLabel.TextAlign=ContentAlignment.MiddleRight;jobTimeLabel.AccessibleName="本次处理耗时";titleRow.Controls.Add(jobTimeLabel,1,0);
            jobOptionsLabel=TextLabel("",10F,FontStyle.Regular,Muted);activity.Controls.Add(jobOptionsLabel,0,2);
            jobDestinationLabel=TextLabel("",9.5F,FontStyle.Regular,Muted);activity.Controls.Add(jobDestinationLabel,0,3);
            activity.Controls.Add(Rule(Canvas),0,4);
            var logHeader=LayoutTable(2,1);logHeader.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));logHeader.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute,Px(108)));
            logHeader.Controls.Add(TextLabel("运行日志",11.5F,FontStyle.Bold,Ink),0,0);
            StyleButton(logDetailButton,"详细日志",false,true);logDetailButton.Margin=Pad(0,0,0,1);logDetailButton.Font=new Font(Font.FontFamily,9F);logDetailButton.Click+=delegate{ToggleLogDetails();};logHeader.Controls.Add(logDetailButton,1,0);activity.Controls.Add(logHeader,0,5);
            logBox.Multiline=true;logBox.ScrollBars=ScrollBars.None;logBox.ReadOnly=true;logBox.WordWrap=true;logBox.Font=new Font(Font.FontFamily,9.5F);
            Mark(logBox,PaintRole.Console);logBox.BorderStyle=BorderStyle.None;logBox.Dock=DockStyle.Fill;logBox.Margin=Pad(0,5,0,0);
            logBox.AccessibleName="简洁运行日志";
            var logArea=LayoutTable(2,1);logArea.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));logArea.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute,Px(13)));activity.Controls.Add(logArea,0,6);
            logArea.Controls.Add(logBox,0,0);var scroll=new LogScrollBar((LogTextBox)logBox);Mark(scroll,PaintRole.Console);scroll.Dock=DockStyle.Fill;scroll.Margin=Pad(0,5,0,0);logArea.Controls.Add(scroll,1,0);
            activity.Controls.Add(Rule(Canvas),0,7);
            var envHeader=LayoutTable(2,1);envHeader.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute,Px(96)));envHeader.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));activity.Controls.Add(envHeader,0,8);
            envHeader.Controls.Add(TextLabel("运行环境",11.5F,FontStyle.Bold,Ink),0,0);
            gpuCheck.Text="NVIDIA CUDA（待检）";gpuCheck.Enabled=false;gpuCheck.ForeColor=Muted;gpuCheck.Font=new Font(Font.FontFamily,9F);gpuCheck.Dock=DockStyle.Fill;gpuCheck.Margin=Pad(0);
            ((MonoCheckBox)gpuCheck).IndicatorStyle=true;envHeader.Controls.Add(gpuCheck,1,0);
            var envButtons=LayoutTable(3,1);envButtons.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute,Px(120)));envButtons.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute,Px(146)));envButtons.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));activity.Controls.Add(envButtons,0,9);
            // Replace idle controls with the two actions that make sense during a setup.
            // Same native action handlers and enabled conditions, no extra tasks.
            var slot1=new Panel();slot1.Size=new Size(1,1);slot1.Dock=DockStyle.Fill;slot1.Margin=Pad(0,3,4,2);envButtons.Controls.Add(slot1,0,0);
            var slot2=new Panel();slot2.Size=new Size(1,1);slot2.Dock=DockStyle.Fill;slot2.Margin=Pad(4,3,0,2);envButtons.Controls.Add(slot2,1,0);
            StyleButton(checkButton,"检查环境",false,true);checkButton.Margin=Pad(0);checkButton.Click+=delegate{CheckEnvironmentAsync();};slot1.Controls.Add(checkButton);
            StyleButton(pauseButton,"暂停安装",false,true);pauseButton.Margin=Pad(0);pauseButton.Enabled=false;pauseButton.Visible=false;pauseButton.Click+=delegate{PauseInstall();};slot1.Controls.Add(pauseButton);
            StyleButton(installButton,"安装 / 接入环境",false,true);installButton.Margin=Pad(0);installButton.Click+=delegate{StartInstall();};slot2.Controls.Add(installButton);
            StyleButton(cancelButton,"取消安装",false,true);cancelButton.Margin=Pad(0);cancelButton.Enabled=false;cancelButton.Visible=false;cancelButton.Click+=delegate{CancelInstall();};slot2.Controls.Add(cancelButton);

            var footer=new EdgeBand(ToolbarBg,true);footer.Padding=Pad(24,11,24,11);root.Controls.Add(footer,0,2);
            var actions=LayoutTable(3,1);actions.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));actions.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute,Px(121)));actions.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute,Px(151)));footer.Controls.Add(actions);
            var statusArea=LayoutTable(2,1);statusArea.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));statusArea.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute,Px(119)));actions.Controls.Add(statusArea,0,0);
            status.Text="状态：等待检查";status.Font=new Font(Font.FontFamily,10F);Mark(status,PaintRole.TextMuted);status.TextAlign=ContentAlignment.MiddleLeft;status.AutoEllipsis=true;status.Dock=DockStyle.Fill;status.Margin=Pad(0);statusArea.Controls.Add(status,0,0);
            busyLine.Dock=DockStyle.Fill;busyLine.Margin=Pad(0,0,17,0);statusArea.Controls.Add(busyLine,1,0);
            Action updateBusy=delegate{busyLine.SetActive(!checkButton.Enabled||!installButton.Enabled||!runButton.Enabled);};
            checkButton.EnabledChanged+=delegate{updateBusy();};installButton.EnabledChanged+=delegate{updateBusy();};runButton.EnabledChanged+=delegate{updateBusy();};updateBusy();
            StyleButton(openButton,"打开输出",false,true);openButton.Margin=Pad(0,0,5,0);openButton.Click+=delegate{OpenOutput();};actions.Controls.Add(openButton,1,0);
            StyleButton(runButton,"开始处理",true);runButton.Margin=Pad(4,0,0,0);runButton.Click+=delegate{StartProcessing();};actions.Controls.Add(runButton,2,0);

            var tip=new ToolTip();tip.SetToolTip(fileBtn,"任选一条或多条音频；也可直接拖入窗口，文件夹仍支持递归处理");
            tip.SetToolTip(checkButton,"只检查本机环境，不下载、不安装");tip.SetToolTip(installButton,"优先复用并验证；必要时下载安装缺失项");
            tip.SetToolTip(logDetailButton,"切换简洁中文进度与完整原始诊断日志");
            tip.SetToolTip(runButton,"使用 NextGen 及当前输出选项开始处理");tip.SetToolTip(themeButton,"仅切换本窗口外观，不改变处理设置");
            inputBox.TextChanged+=delegate{
                if(!applyingInputSelection)pickedInputs=null;
                tip.SetToolTip(inputBox,InputDetails(CurrentInputPaths()));
            };
            outputBox.TextChanged+=delegate{tip.SetToolTip(outputBox,outputBox.Text);};
            uiToolTip=tip;
            tip.SetToolTip(jobTimeLabel,"本次实际处理耗时");
            tip.SetToolTip(inf,"可将一条或多条音频拖入窗口任意位置；拖入单个文件夹仍可递归处理");
            jobTimer.Interval=250;jobTimer.Tick+=delegate{UpdateElapsed();};
            inputBox.TextChanged+=delegate{RefreshJobPresentation();};outputBox.TextChanged+=delegate{RefreshJobPresentation();};
            outputModeBox.SelectedIndexChanged+=delegate{RefreshJobPresentation();};
            outputFormatBox.SelectedIndexChanged+=delegate{RefreshJobPresentation();};
            RefreshJobPresentation();
            inf.TabIndex=0;fileBtn.TabIndex=1;saveRow.TabIndex=2;outf.TabIndex=0;outBtn.TabIndex=1;
            config.TabIndex=3;lf.TabIndex=0;ff.TabIndex=1;
            logDetailButton.TabIndex=0;logBox.TabIndex=1;envButtons.TabIndex=2;slot1.TabIndex=0;slot2.TabIndex=1;checkButton.TabIndex=0;pauseButton.TabIndex=0;installButton.TabIndex=0;cancelButton.TabIndex=0;
            openButton.TabIndex=0;runButton.TabIndex=1;split.TabIndex=0;footer.TabIndex=1;
            BindInputDropTree(this,inf);
        }

        ToolTip uiToolTip;
        protected override void Dispose(bool disposing)
        {
            if(disposing){frameScheduler.Dispose();jobTimer.Stop();jobTimer.Dispose();if(uiToolTip!=null) { uiToolTip.Dispose(); uiToolTip=null; }}
            base.Dispose(disposing);
        }

        static OpenFileDialog CreateInputPicker()
        {
            return new OpenFileDialog{
                Title="选择一条或多条音频",Multiselect=true,CheckFileExists=true,CheckPathExists=true,
                Filter="Audio|*.wav;*.flac;*.mp3;*.m4a;*.aac;*.ogg;*.opus;*.wma"
            };
        }
        void PickFile()
        {
            using(var d=CreateInputPicker())
            {
                var current=CurrentInputPaths();
                if(current.Length>0)
                {
                    try{var dir=Directory.Exists(current[0])?current[0]:Path.GetDirectoryName(current[0]);if(Directory.Exists(dir))d.InitialDirectory=dir;}catch{}
                }
                if(d.ShowDialog(this)==DialogResult.OK&&!ApplySelectedInputs(d.FileNames))
                    MessageBox.Show(this,"请选择有效的音频文件，不包含其他文件。","ASMR Auto Trimmer");
            }
        }

        void PickOutput()
        {
            using (var d = new FolderBrowserDialog())
            {
                d.Description = "选择输出目录";
                if (Directory.Exists(outputBox.Text)) d.SelectedPath = outputBox.Text;
                if (d.ShowDialog(this) == DialogResult.OK) outputBox.Text = d.SelectedPath;
            }
        }

        void OpenOutput()
        {
            var p = outputBox.Text.Trim();
            if (!Directory.Exists(p))
            {
                MessageBox.Show(this, "输出目录尚未创建。", "ASMR Auto Trimmer");
                return;
            }
            Process.Start("explorer.exe", "\"" + p + "\"");
        }

        // Process stdout/stderr can arrive in a burst. Preserve every line in
        // FIFO order, but perform only one native AppendText/scroll per bounded
        // batch and post at most one continuation to the UI message queue.
        void Append(string line)
        {
            if(IsDisposed||Disposing)return;
            bool post=false;
            lock(logLock)
            {
                logQueue.Enqueue(line??"");
                if(!logFlushPosted){logFlushPosted=true;post=true;}
            }
            if(!post)return;
            if(InvokeRequired)PostLogFlush();else FlushLogQueue();
        }
        void PostLogFlush()
        {
            try{BeginInvoke(new Action(FlushLogQueue));}
            catch(InvalidOperationException){lock(logLock)logFlushPosted=false;}
        }
        // The default view is concise; every original diagnostic line is retained.
        static string SimpleLogLine(string line)
        {
            if(String.IsNullOrWhiteSpace(line))return null;
            if(line.StartsWith("已准备 NextGen"))return "请选择音频，点击「开始处理」。";
            if(line.StartsWith("=== 本机环境检查"))return "正在检查本机运行环境…";
            if(line.StartsWith("=== 开始 / "))return "正在准备运行环境…";
            if(line.StartsWith("[check] 总状态:")){
                if(line.Contains("NOT READY"))return "环境尚未准备完整，请点击「安装 / 接入环境」。";
                if(line.Contains("READY"))return "环境已就绪，可以开始剪辑。";
                return "现有环境可复用，仅需更新运行组件。";
            }
            if(line.StartsWith("[processing] mode="))return "开始剪辑，正在识别并保留适合的音频片段…";
            if(line.StartsWith("[reuse]")&&(line.Contains("通过预检")||line.Contains("已验证兼容现有环境")))return "复用现有运行环境，无需重新下载模型。";
            if(line.StartsWith("[setup]"))return "正在补齐缺少的运行组件…";
            if(line.StartsWith("NextGen 完成:")){
                var parts=line.Split('|');
                return parts.Length>=2?"已处理："+parts[0].Substring("NextGen 完成:".Length).Trim()+" · "+parts[1].Trim().Replace("KEEP ","保留 "):line.Replace("NextGen 完成:","已处理：");
            }
            if(line.StartsWith("NextGen 无可保留连续好段:"))return "没有适合保留的片段："+line.Substring("NextGen 无可保留连续好段:".Length).Trim();
            if(line.StartsWith("NextGen 失败:")){
                var detail=line.Substring("NextGen 失败:".Length).Trim();
                int separator=detail.IndexOf(": ",StringComparison.Ordinal);
                var name=separator>=0?detail.Substring(0,separator):detail;
                return "处理失败："+name+"，请查看详细日志。";
            }
            if(line.StartsWith("[summary]")){
                var match=System.Text.RegularExpressions.Regex.Match(line,@"ok=(\d+) rejected=(\d+) failed=(\d+)");
                if(match.Success)return "已完成：成功 "+match.Groups[1].Value+" 条，整轨舍弃 "+match.Groups[2].Value+" 条，失败 "+match.Groups[3].Value+" 条。";
            }
            if(line.StartsWith("[album] merging "))return "正在合并已保留的音频…";
            if(line.StartsWith("[album] done:"))return "合并音频已保存。";
            if(line.StartsWith("[album] no successful"))return "没有可合并的音频。";
            if(line.StartsWith("[album] single-file"))return "单条音频已按单轨保存。";
            if(line.StartsWith("[album-error]")||line.StartsWith("[check-error]")||line.StartsWith("[error]"))return "操作失败，点击「详细日志」查看原因。";
            if(line.StartsWith("[done] 运行环境"))return "运行环境已准备好。";
            if(line.StartsWith("[done] 全部完成"))return "全部处理完成，点击「打开输出」查看结果。";
            if(line.StartsWith("[paused]"))return "已暂停准备环境。";
            if(line.StartsWith("[canceled]"))return "已取消准备环境。";
            return null;
        }
        void ToggleLogDetails()
        {
            detailedLog=!detailedLog;
            logDetailButton.Text=detailedLog?"简洁日志":"详细日志";
            logDetailButton.AccessibleName=logDetailButton.Text;
            logBox.AccessibleName=detailedLog?"完整原始运行日志":"简洁运行日志";
            logBox.Text=(detailedLog?rawLog:simpleLog).ToString();
            logBox.SelectionStart=logBox.TextLength;logBox.ScrollToCaret();
        }
        void FlushLogQueue()
        {
            if(IsDisposed||Disposing)return;
            var chunk=new StringBuilder();var concise=new StringBuilder();bool more;
            lock(logLock)
            {
                int lines=0;
                while(logQueue.Count>0&&lines<128&&(chunk.Length<65536||lines==0))
                {
                    var line=logQueue.Dequeue();chunk.AppendLine(line);lines++;
                    var summary=SimpleLogLine(line);if(summary!=null)concise.AppendLine(summary);
                }
                more=logQueue.Count>0;
                if(!more)logFlushPosted=false;
            }
            rawLog.Append(chunk);simpleLog.Append(concise);
            var view=detailedLog?chunk:concise;
            if(view.Length>0)
            {
                logBox.AppendText(view.ToString());
                logBox.SelectionStart=logBox.TextLength;logBox.ScrollToCaret();
            }
            if(more)PostLogFlush();
        }

        void SetStatus(string message)
        {
            if (InvokeRequired)
            {
                BeginInvoke(new Action<string>(SetStatus), message);
                return;
            }
            status.Text = "状态：" + message;
            Mark(status,PaintRole.TextInk);
        }

        void SetInstallUi(bool running, bool paused)
        {
            if (InvokeRequired)
            {
                BeginInvoke(new Action<bool, bool>(SetInstallUi), running, paused);
                return;
            }
            installRunning = running;
            checkButton.Enabled = !running;
            runButton.Enabled = !running;
            installButton.Enabled = !running;
            installButton.Text = paused ? "继续安装" : "安装 / 接入环境";
            pauseButton.Enabled = running;
            cancelButton.Enabled = running;
            checkButton.Visible = !running;
            installButton.Visible = !running;
            pauseButton.Visible = running;
            cancelButton.Visible = running;
        }

        Dictionary<string, string> ReadProfileValues()
        {
            var d = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            if (File.Exists(ReuseProfilePath))
            {
                foreach (var raw in File.ReadAllLines(ReuseProfilePath))
                {
                    var line = raw.Trim();
                    if (line.Length == 0 || line.StartsWith("#")) continue;
                    var i = line.IndexOf('=');
                    if (i <= 0) continue;
                    var key = line.Substring(0, i).Trim();
                    var val = line.Substring(i + 1).Trim().Trim('"');
                    if (key.Length > 0 && val.Length > 0) d[key] = val;
                }
            }

            string[] keys = new string[] {
                "ASMR_BACKEND", "ASMR_M2D_ONNX", "ASMR_PYTHON", "ASMR_MODEL_ROOT", "ASMR_M2D_REPO",
                "ASMR_M2D_CHECKPOINT", "ASMR_AUDIOSETFIT_SRC", "ASMR_M2D_TORCHSCRIPT", "ASMR_ATST_REPO", "ASMR_ATST_CHECKPOINT"
            };
            foreach (var key in keys)
            {
                var val = Environment.GetEnvironmentVariable(key);
                if (!String.IsNullOrWhiteSpace(val)) d[key] = val.Trim();
            }
            return d;
        }

        bool HasFile(string root, string rel)
        {
            try { return File.Exists(Path.Combine(root, rel)); }
            catch { return false; }
        }

        string LocalOnnxPath()
        {
            return Path.Combine(RuntimeRoot,"models","m2d_clap_2025","m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025","checkpoint-30.runtime-m2d.onnx");
        }
        bool PreferCuda()
        {
            string backend;
            return ReadProfileValues().TryGetValue("ASMR_BACKEND",out backend) && String.Equals(backend,"cuda",StringComparison.OrdinalIgnoreCase);
        }
        ReuseProfile LoadDirectMlProfile(bool validatePython,bool emitLog)
        {
            var graph=LocalOnnxPath();var py=Path.Combine(RuntimeRoot,".venv","Scripts","python.exe");
            if(!File.Exists(py)||!File.Exists(graph)||new FileInfo(graph).Length<100000000||!File.Exists(Path.ChangeExtension(graph,".receipt.json")))return null;
            if(validatePython)
            {
                var code="import onnxruntime as ort,numpy;assert ort.__version__=='1.24.4';assert numpy.__version__=='1.26.4';assert 'DmlExecutionProvider' in ort.get_available_providers()";
                if(RunQuick(py,"-c \""+code+"\"",15000)!=0)return null;
            }
            if(emitLog)Append("[reuse] Local DirectML NextGen environment.");
            return new ReuseProfile(){Backend="directml",Python=py,ModelRoot=Path.Combine(RuntimeRoot,"models"),M2dOnnx=graph,Source="managed DirectML"};
        }
        ReuseProfile LoadReusableProfile(bool validatePython,bool emitLog)
        {
            if(!PreferCuda()){var direct=LoadDirectMlProfile(validatePython,emitLog);if(direct!=null)return direct;}
            return LoadCudaReuseProfile(validatePython,emitLog);
        }
        ReuseProfile LoadCudaReuseProfile(bool validatePython, bool emitLog)
        {
            var d=ReadProfileValues();
            // Honor explicit profiles first. A previously fully managed install
            // may never have created a profile because its adapter, venv and
            // models used to share one directory. Discover only known older
            // managed roots and require the exact same model/source/Python gate.
            if(d.ContainsKey("ASMR_PYTHON")||d.ContainsKey("ASMR_MODEL_ROOT")||
                d.ContainsKey("ASMR_M2D_REPO")||d.ContainsKey("ASMR_AUDIOSETFIT_SRC"))
                return ValidateReuseValues(d,File.Exists(ReuseProfilePath)?ReuseProfilePath:"process environment",validatePython,emitLog);
            foreach(var version in new[]{"0.8.0","0.7.9","0.7.8","0.7.7","0.7.6","0.7.0"})
            {
                var old=Path.Combine(AppBase,version);
                var modelRoot=Path.Combine(old,"models");
                var weightDir=Path.Combine(modelRoot,"m2d_clap_2025","m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025");
                var managed=new Dictionary<string,string>(StringComparer.OrdinalIgnoreCase){
                    {"ASMR_PYTHON",Path.Combine(old,".venv","Scripts","python.exe")},
                    {"ASMR_MODEL_ROOT",modelRoot},
                    {"ASMR_M2D_REPO",Path.Combine(old,"vendor","m2d")},
                    {"ASMR_AUDIOSETFIT_SRC",Path.Combine(old,"vendor","audiosetfit","src")},
                    {"ASMR_M2D_CHECKPOINT",Path.Combine(weightDir,"checkpoint-30.pth")}
                };
                var ts=Path.Combine(weightDir,"checkpoint-30.runtime-m2d.ts");
                if(File.Exists(ts))managed["ASMR_M2D_TORCHSCRIPT"]=ts;
                var found=ValidateReuseValues(managed,"managed runtime "+version,validatePython,emitLog);
                if(found!=null)return found;
            }
            return null;
        }
        ReuseProfile ValidateReuseValues(Dictionary<string,string> d,string source,bool validatePython,bool emitLog)
        {
            string py,modelRoot;
            if(!d.TryGetValue("ASMR_PYTHON",out py)||!d.TryGetValue("ASMR_MODEL_ROOT",out modelRoot))return null;
            if(!File.Exists(py)||!Directory.Exists(modelRoot))return null;
            var p=new ReuseProfile();p.Python=py;p.ModelRoot=modelRoot;p.Source=source;
            d.TryGetValue("ASMR_M2D_REPO",out p.M2dRepo);d.TryGetValue("ASMR_AUDIOSETFIT_SRC",out p.AudioSetFitSrc);
            var modelDir=Path.Combine(modelRoot,"m2d_clap_2025","m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025");
            if(!d.TryGetValue("ASMR_M2D_CHECKPOINT",out p.M2dCheckpoint))p.M2dCheckpoint=Path.Combine(modelDir,"checkpoint-30.pth");
            if(!d.TryGetValue("ASMR_M2D_TORCHSCRIPT",out p.M2dTorchScript))p.M2dTorchScript=Path.Combine(Path.GetDirectoryName(p.M2dCheckpoint),"checkpoint-30.runtime-m2d.ts");
            bool hasTrace=File.Exists(p.M2dTorchScript)&&new FileInfo(p.M2dTorchScript).Length>100000000;
            bool hasFull=File.Exists(p.M2dCheckpoint)&&new FileInfo(p.M2dCheckpoint).Length==ExpectedM2dWeightBytes;
            if(hasTrace){if(!hasFull&&!File.Exists(Path.ChangeExtension(p.M2dTorchScript,".receipt.json")))return null;}
            else {
                if(!hasFull||!Directory.Exists(p.M2dRepo)||!File.Exists(Path.Combine(p.M2dRepo,"examples","portable_m2d.py")))return null;
                var rev=Path.Combine(p.M2dRepo,".asmr_source_revision");if(!File.Exists(rev)||File.ReadAllText(rev).Trim()!="3d0c4de9447c404a8d3f9f37e04f53bc902e09b3")return null;
            }
            if (validatePython)
            {
                var code = "import torch,numpy;assert torch.__version__=='2.13.0+cu126';assert numpy.__version__=='1.26.4';assert torch.cuda.is_available()";
                var rc = RunQuick(p.Python, "-c \"" + code + "\"", 15000);
                if (rc != 0) return null;
            }

            if (emitLog)
            {
                Append("[reuse] 已验证兼容现有环境。");
                Append("[reuse] Python: " + p.Python);
                Append("[reuse] Models: " + p.ModelRoot);
                Append("[reuse] M2D: " + p.M2dRepo);
                Append("[reuse] M2D trace: " + p.M2dTorchScript);
            }
            return p;
        }

        void ApplyProfileEnvironment(ProcessStartInfo psi, ReuseProfile profile)
        {
            if (profile == null) return;
            foreach (var kv in profile.EnvironmentMap())
                psi.EnvironmentVariables[kv.Key] = kv.Value;
        }

        static string HashBytes(byte[] data)
        {
            using (var sha = SHA256.Create())
                return BitConverter.ToString(sha.ComputeHash(data)).Replace("-", "").ToLowerInvariant();
        }

        static string HashFile(string path)
        {
            using (var sha = SHA256.Create())
            using (var stream = File.OpenRead(path))
                return BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", "").ToLowerInvariant();
        }

        // The build embeds this exact manifest in the launcher EXE. A copied
        // VERSION or a sparse old runtime with matching filenames is insufficient.
        internal static bool RuntimePayloadMatches(string root)
        {
            try
            {
                if (!Directory.Exists(root)) return false;
                var ver = Path.Combine(root, "VERSION");
                var index = Path.Combine(root, "runtime.identity.tsv");
                if (!File.Exists(ver) || File.ReadAllText(ver).Trim() != AppVersion ||
                    !File.Exists(index)) return false;
                byte[] expected;
                using (var res = Assembly.GetExecutingAssembly().GetManifestResourceStream("ASMRRuntimeIdentity"))
                {
                    if (res == null) return false;
                    using (var m = new MemoryStream()) { res.CopyTo(m); expected = m.ToArray(); }
                }
                if (HashBytes(expected) != HashFile(index)) return false;
                string[] lines = new UTF8Encoding(false, true).GetString(expected).Split(new char[] {'\n'}, StringSplitOptions.RemoveEmptyEntries);
                if (lines.Length < 2 || lines[0].TrimEnd('\r') != "VERSION\t" + AppVersion) return false;
                string fullRoot = Path.GetFullPath(root).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar) + Path.DirectorySeparatorChar;
                var paths = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                for (int i = 1; i < lines.Length; i++)
                {
                    var parts = lines[i].TrimEnd('\r').Split('\t');
                    if (parts.Length != 2 || parts[0].Length != 64) return false;
                    string relative = parts[1];
                    if (relative.Length == 0 || Path.IsPathRooted(relative) || relative.Contains(":") ||
                        relative.Contains("\\") || Array.Exists(relative.Split('/'), x => x.Length == 0 || x == "." || x == "..")) return false;
                    if (!paths.Add(relative)) return false;
                    var target = Path.GetFullPath(Path.Combine(fullRoot, relative.Replace('/', Path.DirectorySeparatorChar)));
                    if (!target.StartsWith(fullRoot, StringComparison.OrdinalIgnoreCase) ||
                        !File.Exists(target) || HashFile(target) != parts[0]) return false;
                }
                return paths.Contains("VERSION") && paths.Contains("engine.py") &&
                    paths.Contains("asmr_batch_trim.py") && paths.Contains("nextgen_selector.py") &&
                    paths.Contains("nextgen_atst_shadow.py") && paths.Contains("verify_install.py");
            }
            catch { return false; }
        }

        bool RuntimeFilesCurrent() { return RuntimePayloadMatches(RuntimeRoot); }

        internal static void ApplyVerifiedRuntimeArchive(string zipPath, string root)
        {
            byte[] raw;
            using (var embedded = Assembly.GetExecutingAssembly().GetManifestResourceStream("ASMRRuntimeIdentity"))
            {
                if (embedded == null) throw new InvalidDataException("Missing embedded runtime identity.");
                using (var mem = new MemoryStream()) { embedded.CopyTo(mem); raw = mem.ToArray(); }
            }
            string[] lines = new UTF8Encoding(false, true).GetString(raw).Split(new char[] {'\n'}, StringSplitOptions.RemoveEmptyEntries);
            if (lines.Length < 2 || lines[0].TrimEnd('\r') != "VERSION\t" + AppVersion) throw new InvalidDataException("Invalid embedded version.");
            var expected = new Dictionary<string,string>(StringComparer.OrdinalIgnoreCase);
            for (int i = 1; i < lines.Length; i++)
            {
                string[] part = lines[i].TrimEnd('\r').Split('\t');
                if (part.Length != 2 || part[0].Length != 64 || !ArchiveMemberSafe(part[1])) throw new InvalidDataException("Invalid embedded member.");
                expected.Add(part[1], part[0]);
            }
            expected.Add("runtime.identity.tsv", HashBytes(raw));
            string fullRoot = Path.GetFullPath(root).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar) + Path.DirectorySeparatorChar;
            using (var archive = ZipFile.OpenRead(zipPath))
            {
                var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                foreach (var entry in archive.Entries)
                {
                    // Our release contains only exact file entries and no unlisted material.
                    string wanted;
                    if (!ArchiveMemberSafe(entry.FullName) || !expected.TryGetValue(entry.FullName, out wanted) || !seen.Add(entry.FullName))
                        throw new InvalidDataException("Unknown or duplicate runtime archive member.");
                    string observed;
                    using (var sha = SHA256.Create())
                    using (var stream = entry.Open()) observed = BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", "").ToLowerInvariant();
                    if (observed != wanted) throw new InvalidDataException("Runtime archive member hash mismatch: " + entry.FullName);
                }
                if (seen.Count != expected.Count) throw new InvalidDataException("Runtime archive is incomplete.");
                // Only verified paths and bytes are copied, preserving installed venv, model caches and local configuration.
                Directory.CreateDirectory(root);
                foreach (var entry in archive.Entries)
                {
                    var target = Path.GetFullPath(Path.Combine(fullRoot, entry.FullName.Replace('/', Path.DirectorySeparatorChar)));
                    if (!target.StartsWith(fullRoot, StringComparison.OrdinalIgnoreCase)) throw new InvalidDataException("Unsafe runtime destination.");
                    Directory.CreateDirectory(Path.GetDirectoryName(target));
                    entry.ExtractToFile(target, true);
                }
            }
            if (!RuntimePayloadMatches(root)) throw new InvalidDataException("Installed runtime identity does not match launcher.");
        }

        static bool ArchiveMemberSafe(string name)
        {
            return !String.IsNullOrEmpty(name) && !Path.IsPathRooted(name) && !name.Contains(":") && !name.Contains("\\") &&
                !Array.Exists(name.Split('/'), x => x.Length == 0 || x == "." || x == "..");
        }

        void CheckEnvironmentAsync()
        {
            if (installRunning) return;
            checkButton.Enabled = false;
            SetStatus("检查中...");
            Task.Factory.StartNew(delegate
            {
                try
                {
                    Append("=== 本机环境检查（不联网） ===");
                    bool gpu = CommandAvailable("nvidia-smi.exe") && RunQuick("nvidia-smi.exe", "-L", 5000) == 0;
                    SetGpu(gpu);
                    Append("[check] NVIDIA GPU/driver: " + (gpu ? "OK" : "未检测到"));

                    bool ffmpeg = CommandAvailable("ffmpeg.exe") && CommandAvailable("ffprobe.exe");
                    Append("[check] FFmpeg/ffprobe: " + (ffmpeg ? "OK" : "未安装"));

                    var versionFile = Path.Combine(RuntimeRoot, "VERSION");
                    string runtimeVersion = File.Exists(versionFile) ? File.ReadAllText(versionFile).Trim() : "";
                    bool runtimeCurrent = RuntimeFilesCurrent();
                    Append("[check] 产品 Runtime: " + (runtimeCurrent ? ("OK v" + AppVersion) :
                        (runtimeVersion.Length > 0 ? ("已有 v" + runtimeVersion + "，需要更新小型 adapter") : "未安装")));

                    bool localPython = File.Exists(Path.Combine(RuntimeRoot, ".venv", "Scripts", "python.exe"));
                    Append("[check] 产品托管 Python: " + (localPython ? "存在" : "不存在"));

                    var localWeight = Path.Combine(RuntimeRoot, "models", "m2d_clap_2025",
                        "m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025", "checkpoint-30.pth");
                    var localTrace=Path.Combine(Path.GetDirectoryName(localWeight),"checkpoint-30.runtime-m2d.ts");
                bool localM2d = (File.Exists(LocalOnnxPath())&&File.Exists(Path.ChangeExtension(LocalOnnxPath(),".receipt.json"))) || (File.Exists(localTrace)&&new FileInfo(localTrace).Length>100000000&&File.Exists(Path.ChangeExtension(localTrace,".receipt.json"))) || (File.Exists(localWeight) && new FileInfo(localWeight).Length == ExpectedM2dWeightBytes);
                    Append("[check] 产品托管 M2D checkpoint: " + (localM2d ? "OK" : "未完成"));

                    var reuse = LoadReusableProfile(true, true);
                    if (reuse != null)
                    {
                        Append("[check] 可复用现有环境: READY。不会重复下载 Python / 模型。");
                        if (runtimeCurrent)
                            Append("[check] 总状态: READY；现有环境可以直接接入。");
                        else
                            Append("[check] 总状态: 现有环境完整；只需更新约 4 MB runtime adapter。");
                        SetStatus(runtimeCurrent ? "已有环境可直接复用" : "已有环境完整，仅需小更新");
                    }
                    else
                    {
                        bool ready = IsEnvironmentReady();
                        Append("[check] 可复用现有环境: 未发现完整兼容配置。");
                        Append("[check] 总状态: " + (ready ? "READY" : "NOT READY；需要安装缺失项。"));
                        SetStatus(ready ? "环境就绪" : "存在缺失项");
                    }
                }
                catch (Exception ex)
                {
                    Append("[check-error] " + ex.Message);
                    SetStatus("检查失败");
                }
                finally
                {
                    BeginInvoke(new Action(delegate { checkButton.Enabled = true; }));
                }
            });
        }

        void SetGpu(bool ok)
        {
            if (InvokeRequired)
            {
                BeginInvoke(new Action<bool>(SetGpu), ok);
                return;
            }
            gpuCheck.Checked = ok;
            gpuCheck.Text = ok ? "GPU 推理可用" : "GPU 未检测到";
        }

        bool IsEnvironmentReady()
        {
            var ready = Path.Combine(RuntimeRoot, ".ready-v" + AppVersion);
            if (!RuntimeFilesCurrent() || !File.Exists(ready)) return false;
            var marker = File.ReadAllText(ready).Trim();
            if(marker.StartsWith("ready directml",StringComparison.OrdinalIgnoreCase))return LoadDirectMlProfile(false,false)!=null;
            if(marker.StartsWith("ready external cuda",StringComparison.OrdinalIgnoreCase))return LoadCudaReuseProfile(false,false)!=null;
            return false;
        }

        void StartInstall()
        {
            if (installRunning) return;
            bool useCuda=PreferCuda();
            bool consent=useCuda||LoadDirectMlProfile(false,false)!=null;
            if(!consent)
            {
                consent=MessageBox.Show(this,
                    "首次准备 DirectML 需要从 NTT 官方来源取得 M2D 模型，并在本机转换。上游许可证仅授权内部非商业研究评估，限制修改和再分发。仅在您有适用授权时继续；模型不随本程序分发。\n\n许可：https://github.com/nttcslab/m2d/blob/master/LICENSE.pdf",
                    "M2D 上游授权",MessageBoxButtons.OKCancel,MessageBoxIcon.Information)==DialogResult.OK;
                if(!consent)return;
            }
            pauseRequested = false;
            cancelRequested = false;
            SetInstallUi(true, false);
            SetStatus("准备环境...");
            Append("=== 开始 / 继续环境接入 ===");

            Task.Factory.StartNew(delegate
            {
                try
                {
                    EnsureRuntimeFiles();
                    CheckInterrupted();

                    var legacy=LoadCudaReuseProfile(true,true);
                    var local=LoadDirectMlProfile(true,true);
                    if(useCuda)
                    {
                        if(legacy==null)throw new Exception("No verified compatible existing CUDA environment.");
                        RunVerifyWithProfile(legacy);
                    }
                    else if(local!=null)RunVerifyWithProfile(local);
                    else
                    {
                        Append("[setup] DirectML lean environment.");
                        try{RunSetup(legacy,consent);}
                        catch(InstallPausedException){throw;}
                        catch(InstallCanceledException){throw;}
                        catch(Exception ex)
                        {
                            if(legacy==null)throw;
                            Append("[setup] DirectML setup did not pass: "+ex.Message);
                            Append("[reuse] Existing CUDA environment retained as compatibility fallback; no CUDA downloads.");
                            RunVerifyWithProfile(legacy);
                        }
                    }

                    CheckInterrupted();
                    Append("[done] 运行环境已准备好。");
                    SetStatus("环境就绪");
                    SetInstallUi(false, false);
                }
                catch (InstallPausedException)
                {
                    Append("[paused] 环境准备已暂停；缓存与已下载内容保留。");
                    SetStatus("已暂停");
                    SetInstallUi(false, true);
                }
                catch (InstallCanceledException)
                {
                    Append("[canceled] 环境准备已取消；缓存保留，之后可以继续。");
                    SetStatus("已取消");
                    SetInstallUi(false, false);
                }
                catch (Exception ex)
                {
                    Append("[error] " + ex.Message);
                    SetStatus("环境准备失败");
                    SetInstallUi(false, false);
                    BeginInvoke(new Action(delegate
                    {
                        MessageBox.Show(this, ex.Message, "ASMR Auto Trimmer - 环境错误", MessageBoxButtons.OK, MessageBoxIcon.Error);
                    }));
                }
            });
        }

        void RunVerifyWithProfile(ReuseProfile reuse)
        {
            var verify = Path.Combine(RuntimeRoot, "verify_install.py");
            var rc = RunProcess(
                reuse.Python,
                "\"" + verify + "\"",
                RuntimeRoot,
                true,
                reuse
            );
            CheckInterrupted();
            if (rc != 0) throw new Exception("现有环境完整性验证失败，退出码 " + rc + "。");

            var ready = Path.Combine(RuntimeRoot, ".ready-v" + AppVersion);
            File.WriteAllText(ready, (reuse.Backend=="directml"?"ready directml ":"ready external cuda ") + DateTime.Now.ToString("o") + Environment.NewLine);
            File.WriteAllText(Path.Combine(RuntimeRoot, ".active-reuse-profile"),
                ReuseProfilePath + Environment.NewLine);
            Append("[reuse] VERIFY_OK；已接入现有环境。");
        }

        void PauseInstall()
        {
            if (!installRunning) return;
            pauseRequested = true;
            Append("[pause] 正在暂停当前环境步骤...");
            SetStatus("正在暂停...");
            KillCurrentProcessTree();
        }

        void CancelInstall()
        {
            if (!installRunning) return;
            cancelRequested = true;
            Append("[cancel] 正在取消当前环境步骤...");
            SetStatus("正在取消...");
            KillCurrentProcessTree();
        }

        void StartProcessing()
        {
            if (installRunning) return;
            var paths=NormalizeInputSelection(CurrentInputPaths());
            if (paths==null)
            {
                MessageBox.Show(this, "请先选择一条或多条有效音频，或拖入单个文件夹。", "ASMR Auto Trimmer");
                return;
            }
            if (String.IsNullOrWhiteSpace(outputBox.Text))
            {
                MessageBox.Show(this, "请选择输出目录。", "ASMR Auto Trimmer");
                return;
            }
            if (!IsEnvironmentReady())
            {
                var reuse = LoadReusableProfile(true, false);
                var msg = reuse != null
                    ? "已发现完整兼容的现有环境，但 v0.8.1 runtime 尚未接入。\n\n请点击“安装 / 接入环境”。这只会更新小型 runtime adapter，不会重复下载大模型。"
                    : "运行环境尚未准备完整。\n\n“检查环境”不会下载；请点击“安装 / 接入环境”完成缺失项。";
                MessageBox.Show(this, msg, "ASMR Auto Trimmer");
                return;
            }

            string mode,format,outputLayout,args,listFile=null;
            try
            {
                args=PrepareInputArguments(paths,out listFile,out mode,out format,out outputLayout);
            }
            catch(Exception ex)
            {
                if(listFile!=null)try{File.Delete(listFile);}catch{}
                MessageBox.Show(this,ex.Message,"ASMR Auto Trimmer");return;
            }
            string output=outputBox.Text.Trim();

            checkButton.Enabled = false;
            installButton.Enabled = false;
            runButton.Enabled = false;
            runButton.Text = "处理中…";runButton.AccessibleName=runButton.Text;
            BeginJobPresentation();
            SetStatus("处理中...");
            Task.Factory.StartNew(delegate
            {
                bool completed=false;
                try
                {
                    RunEngine(args, output, mode, format, outputLayout);
                    completed=true;
                    Append("[done] 全部完成。");
                    SetStatus("就绪");
                }
                catch (Exception ex)
                {
                    Append("[error] " + ex.Message);
                    SetStatus("处理失败");
                    BeginInvoke(new Action(delegate
                    {
                        MessageBox.Show(this, ex.Message, "ASMR Auto Trimmer - Error", MessageBoxButtons.OK, MessageBoxIcon.Error);
                    }));
                }
                finally
                {
                    if(listFile!=null)try{File.Delete(listFile);}catch{}
                    BeginInvoke(new Action(delegate
                    {
                        EndJobPresentation(completed);
                        checkButton.Enabled = true;
                        installButton.Enabled = true;
                        runButton.Text = "开始处理";runButton.AccessibleName=runButton.Text;
                        runButton.Enabled = true;
                    }));
                }
            });
        }

        void CheckInterrupted()
        {
            if (cancelRequested) throw new InstallCanceledException();
            if (pauseRequested) throw new InstallPausedException();
        }

        void EnsureRuntimeFiles()
        {
            if (RuntimeFilesCurrent()) return;
#if LOCAL_PREVIEW
            var localArchive=Path.Combine(AppDomain.CurrentDomain.BaseDirectory,"runtime-v"+AppVersion+".zip");
            if(!File.Exists(localArchive))throw new Exception("预览版本地运行时压缩包缺失，请保留整个试用目录。");
            Directory.CreateDirectory(RuntimeRoot);
            ApplyVerifiedRuntimeArchive(localArchive,RuntimeRoot);
#else
            var localArchive=Path.Combine(AppBase,"packages","runtime-v"+AppVersion+".zip");
            if(File.Exists(localArchive)){
                Directory.CreateDirectory(RuntimeRoot);
                ApplyVerifiedRuntimeArchive(localArchive,RuntimeRoot);
                Append("[bootstrap] 已从本机校验包接入运行组件。");
                return;
            }


            Append("[bootstrap] 更新 runtime-v" + AppVersion + ".zip（约 4 MB，可断点续传）...");
            Directory.CreateDirectory(RuntimeRoot);
            var zip = Path.Combine(Path.GetTempPath(), "asmr-auto-trimmer-runtime-" + AppVersion + ".zip");
            DownloadFileResumable(RuntimeUrl, zip);
            CheckInterrupted();

            ApplyVerifiedRuntimeArchive(zip, RuntimeRoot);
            File.Delete(zip);

            if (!RuntimeFilesCurrent())
                throw new Exception("Runtime 更新后版本或关键文件不正确。");
            Append("[bootstrap] runtime 已更新到 v" + AppVersion + "。");
#endif
        }

        void DownloadFileResumable(string url, string finalPath)
        {
            var part = finalPath + ".part";
            ServicePointManager.SecurityProtocol = (SecurityProtocolType)3072;

            while (true)
            {
                CheckInterrupted();
                long existing = File.Exists(part) ? new FileInfo(part).Length : 0L;
                var req = (HttpWebRequest)WebRequest.Create(url);
                req.UserAgent = "ASMR-Auto-Trimmer/" + AppVersion;
                req.AllowAutoRedirect = true;
                if (existing > 0) req.AddRange(existing);

                using (var resp = (HttpWebResponse)req.GetResponse())
                {
                    bool partial = resp.StatusCode == HttpStatusCode.PartialContent;
                    if (existing > 0 && !partial)
                    {
                        Append("[download] 服务器未接受断点，重新开始该小文件。");
                        try { File.Delete(part); } catch { }
                        continue;
                    }

                    long total = resp.ContentLength > 0 ? existing + resp.ContentLength : -1L;
                    using (var input = resp.GetResponseStream())
                    using (var output = new FileStream(part, existing > 0 ? FileMode.Append : FileMode.Create, FileAccess.Write, FileShare.Read))
                    {
                        var buffer = new byte[1024 * 256];
                        long done = existing;
                        long lastShown = -1;
                        while (true)
                        {
                            CheckInterrupted();
                            int n = input.Read(buffer, 0, buffer.Length);
                            if (n <= 0) break;
                            output.Write(buffer, 0, n);
                            done += n;
                            if (total > 0)
                            {
                                long pct = done * 100 / total;
                                if (pct != lastShown && (pct % 5 == 0 || pct == 100))
                                {
                                    lastShown = pct;
                                    SetStatus("下载 runtime " + pct + "%");
                                }
                            }
                        }
                    }
                }
                break;
            }

            CheckInterrupted();
            if (File.Exists(finalPath)) File.Delete(finalPath);
            File.Move(part, finalPath);
        }

        void RunSetup(ReuseProfile legacy,bool consent)
        {
#if LOCAL_PREVIEW
            throw new Exception("本地预览只复用已验证的现有 Python/模型，不联网安装。");
#else
            var ps = Path.Combine(RuntimeRoot, "setup.ps1");
            string setupArgs="-NoLogo -NoProfile -ExecutionPolicy Bypass -File "+QuoteArg(ps);
            if(consent)setupArgs+=" -M2dEvaluationConsent";
            if(legacy!=null)
            {
                if(File.Exists(legacy.M2dTorchScript))setupArgs+=" -ReuseTrace "+QuoteArg(legacy.M2dTorchScript);
                if(File.Exists(legacy.M2dCheckpoint))setupArgs+=" -ReuseWeight "+QuoteArg(legacy.M2dCheckpoint);
            }
            var rc = RunProcess(
                "powershell.exe",
                setupArgs,
                RuntimeRoot,
                true,
                null
            );
            CheckInterrupted();
            if (rc != 0) throw new Exception("运行环境安装失败，退出码 " + rc + "，请查看日志。");
#endif
        }

        static string QuoteArg(string value)
        {
            var result=new StringBuilder("\"");int slashes=0;
            foreach(char c in value??"")
            {
                if(c=='\\'){slashes++;continue;}
                if(c=='"'){result.Append('\\',2*slashes+1).Append('"');}
                else{result.Append('\\',slashes).Append(c);}
                slashes=0;
            }
            return result.Append('\\',2*slashes).Append('"').ToString();
        }
        string CaptureEngineArguments(out string mode, out string format, out string outputLayout)
        {
            return CaptureEngineArgumentsFor(CurrentInputPaths(),null,out mode,out format,out outputLayout);
        }
        string PrepareInputArguments(string[] paths,out string listFile,out string mode,out string format,out string outputLayout)
        {
            listFile=null;
            var args=CaptureEngineArgumentsFor(paths,null,out mode,out format,out outputLayout);
            if(args.Length<=30000)return args;
            // A unique, local UTF-8 manifest prevents CreateProcess length
            // limits from silently truncating a large exact file selection.
            listFile=Path.Combine(Path.GetTempPath(),"asmr-selection-"+Guid.NewGuid().ToString("N")+".txt");
            try
            {
                using(var stream=new FileStream(listFile,FileMode.CreateNew,FileAccess.Write,FileShare.None))
                using(var writer=new StreamWriter(stream,new UTF8Encoding(false)))
                    foreach(string path in paths)writer.WriteLine(path);
                return CaptureEngineArgumentsFor(paths,listFile,out mode,out format,out outputLayout);
            }
            catch {try{File.Delete(listFile);}catch{} throw;}
        }
        string CaptureEngineArgumentsFor(string[] paths,string inputList,out string mode,out string format,out string outputLayout)
        {
            var engine = Path.Combine(RuntimeRoot, "engine.py");
            outputLayout = "tracks";
            if (outputModeBox.SelectedIndex == 1) outputLayout = "album";
            else if (outputModeBox.SelectedIndex == 2) outputLayout = "both";

            mode = "nextgen";


            format = "flac";
            if (outputFormatBox.SelectedIndex == 1) format = "wav";
            else if (outputFormatBox.SelectedIndex == 2) format = "m4a";
            else if (outputFormatBox.SelectedIndex == 3) format = "mp3";

            var command=new StringBuilder(QuoteArg(engine));
            if(inputList!=null)command.Append(" --input-list ").Append(QuoteArg(inputList));
            else foreach(var path in paths)command.Append(" --input ").Append(QuoteArg(path));
            string args=command.Append(" --output ").Append(QuoteArg(outputBox.Text.Trim()))
                .Append(" --mode ").Append(mode).Append(" --format ").Append(format)
                .Append(" --output-layout ").Append(outputLayout).ToString();
            return args;
        }

        void RunEngine(string args, string output, string mode, string format, string outputLayout)
        {
            Directory.CreateDirectory(output);
            string marker=File.ReadAllText(Path.Combine(RuntimeRoot,".ready-v"+AppVersion)).Trim();
            var reuse=marker.StartsWith("ready directml",StringComparison.OrdinalIgnoreCase)?LoadDirectMlProfile(false,false):LoadCudaReuseProfile(false,false);
            if(reuse==null)throw new Exception("Verified runtime profile no longer available.");
            string py=reuse.Python;
            Append("[processing] inference backend="+reuse.Backend);

            if (!File.Exists(py)) throw new Exception("Python runtime 不存在：" + py);

            Append("[processing] mode=" + mode + " format=" + format);
            Append("[output] layout=" + outputLayout);
            var rc = RunProcess(py, args, RuntimeRoot, false, reuse);
            if (rc != 0) throw new Exception("音频处理失败，退出码 " + rc + "，请查看日志。");
        }

        int RunProcess(string exe, string args, string cwd, bool installationProcess, ReuseProfile reuse)
        {
            Append("> " + Path.GetFileName(exe) + " " + args);
            var p = new Process();
            p.StartInfo.FileName = exe;
            p.StartInfo.Arguments = args;
            p.StartInfo.WorkingDirectory = cwd;
            p.StartInfo.UseShellExecute = false;
            p.StartInfo.CreateNoWindow = true;
            p.StartInfo.RedirectStandardOutput = true;
            p.StartInfo.RedirectStandardError = true;
            if(!installationProcess)
            {
                // Match Python's redirected streams to the GUI reader so Unicode
                // track names and status prefixes survive Windows code pages.
                p.StartInfo.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
                p.StartInfo.StandardOutputEncoding = Encoding.UTF8;
                p.StartInfo.StandardErrorEncoding = Encoding.UTF8;
            }
            string[] profileKeys = new string[] {
                "ASMR_BACKEND", "ASMR_M2D_ONNX", "ASMR_PYTHON", "ASMR_V9_PYTHON", "ASMR_MODEL_ROOT",
                "ASMR_M2D_REPO", "ASMR_M2D_CHECKPOINT", "ASMR_AUDIOSETFIT_SRC", "ASMR_M2D_TORCHSCRIPT", "ASMR_ATST_REPO", "ASMR_ATST_CHECKPOINT"
            };
            foreach (var key in profileKeys) p.StartInfo.EnvironmentVariables.Remove(key);
            ApplyProfileEnvironment(p.StartInfo, reuse);
            p.OutputDataReceived += delegate(object sender, DataReceivedEventArgs e) { if (e.Data != null) Append(e.Data); };
            p.ErrorDataReceived += delegate(object sender, DataReceivedEventArgs e) { if (e.Data != null) Append(e.Data); };

            if (installationProcess)
            {
                lock (processLock) { currentProcess = p; }
            }

            try
            {
                p.Start();
                p.BeginOutputReadLine();
                p.BeginErrorReadLine();
                p.WaitForExit();
                if (installationProcess) CheckInterrupted();
                return p.ExitCode;
            }
            finally
            {
                if (installationProcess)
                {
                    lock (processLock)
                    {
                        if (Object.ReferenceEquals(currentProcess, p)) currentProcess = null;
                    }
                }
                p.Dispose();
            }
        }

        void KillCurrentProcessTree()
        {
            Process p = null;
            lock (processLock) { p = currentProcess; }
            if (p == null) return;

            try
            {
                if (p.HasExited) return;
                var killer = new Process();
                killer.StartInfo.FileName = "taskkill.exe";
                killer.StartInfo.Arguments = "/PID " + p.Id + " /T /F";
                killer.StartInfo.UseShellExecute = false;
                killer.StartInfo.CreateNoWindow = true;
                killer.Start();
                killer.WaitForExit(5000);
                killer.Dispose();
            }
            catch (Exception ex)
            {
                Append("[pause] 停止当前环境进程时出现提示：" + ex.Message);
            }
        }

        bool CommandAvailable(string name)
        {
            var paths = (Environment.GetEnvironmentVariable("PATH") ?? "").Split(';');
            foreach (var raw in paths)
            {
                var dir = raw.Trim().Trim('"');
                if (String.IsNullOrEmpty(dir)) continue;
                try
                {
                    if (File.Exists(Path.Combine(dir, name))) return true;
                }
                catch { }
            }
            return false;
        }

        int RunQuick(string exe, string args, int timeoutMs)
        {
            try
            {
                var p = new Process();
                p.StartInfo.FileName = exe;
                p.StartInfo.Arguments = args;
                p.StartInfo.UseShellExecute = false;
                p.StartInfo.CreateNoWindow = true;
                p.StartInfo.RedirectStandardOutput = true;
                p.StartInfo.RedirectStandardError = true;
                p.Start();
                if (!p.WaitForExit(timeoutMs))
                {
                    try { p.Kill(); } catch { }
                    return -1;
                }
                return p.ExitCode;
            }
            catch { return -1; }
        }

        [STAThread]
        public static void Main()
        {
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new MainForm());
        }
    }
}
