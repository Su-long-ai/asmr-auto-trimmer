using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Reflection;
using System.Windows.Forms;
using ASMRAutoTrimmer;

// Native WM_PAINT measurement. No screen capture is used in the timing loop,
// no global mouse/keyboard, and no engine process.
public static class UiFrameBench
{
    sealed class QuietForm:MainForm{protected override bool ShowWithoutActivation{get{return true;}}}
    static T Field<T>(MainForm f,string n){return (T)typeof(MainForm).GetField(n,BindingFlags.Instance|BindingFlags.NonPublic).GetValue(f);}
    static void Fire(Control c,string method,EventArgs args){c.GetType().GetMethod(method,BindingFlags.Instance|BindingFlags.NonPublic).Invoke(c,new object[]{args});}
    static double Ms(long ticks){return 1000.0*ticks/Stopwatch.Frequency;}
    sealed class PaintTap:NativeWindow,IDisposable
    {
        readonly Control owner;readonly FieldInfo hover;
        public readonly List<double> timestamps=new List<double>();
        public readonly List<float> values=new List<float>();
        public bool Active;public long Start;
        public int Paints;
        public PaintTap(Control c,bool recordValue)
        {owner=c;hover=recordValue?c.GetType().GetField("hover",BindingFlags.Instance|BindingFlags.NonPublic):null;AssignHandle(c.Handle);}
        protected override void WndProc(ref Message m)
        {
            bool paint=m.Msg==0x000f;long before=paint?Stopwatch.GetTimestamp():0;
            base.WndProc(ref m);
            if(paint)
            {
                Paints++;
                if(Active&&hover!=null)
                {
                    float value=(float)hover.GetValue(owner);
                    if(values.Count==0||Math.Abs(value-values[values.Count-1])>.00001f)
                    {timestamps.Add(Ms(before-Start));values.Add(value);}
                }
            }
        }
        public void Reset(){timestamps.Clear();values.Clear();Start=Stopwatch.GetTimestamp();Active=true;}
        public void Dispose(){ReleaseHandle();}
    }
    static double Median(List<double> a){a.Sort();return a.Count==0?0:a[a.Count/2];}
    static double P95(List<double> a){a.Sort();return a.Count==0?0:a[Math.Min(a.Count-1,(int)Math.Ceiling(.95*a.Count)-1)];}
    static SplitContainer Split(Control c){if(c is SplitContainer)return (SplitContainer)c;foreach(Control v in c.Controls){var r=Split(v);if(r!=null)return r;}return null;}
    [STAThread]
    public static void Main(string[] args)
    {
        Application.EnableVisualStyles();Application.SetCompatibleTextRenderingDefault(false);
        var process=Process.GetCurrentProcess();
        using(var f=new QuietForm())
        {
            f.ShowInTaskbar=false;f.StartPosition=FormStartPosition.Manual;f.Location=new Point(-12000,-12000);f.Show();f.Location=new Point(-12000,-12000);
            var run=Field<Button>(f,"runButton");var log=Field<TextBox>(f,"logBox");var theme=Field<Button>(f,"themeButton");
            var logScroll=log.Parent.Controls[1];
            var lines=new List<string>();lines.Add("TRANSITION,INDEX,MS,HOVER");
            using(var tap=new PaintTap(run,true))
            using(var logTap=new PaintTap(logScroll,false))
            using(var phase=new System.Windows.Forms.Timer())
            {
                int step=-1;var allIntervals=new List<double>();var frameCounts=new List<double>();var startLatencies=new List<double>();
                phase.Interval=210;
                phase.Tick+=delegate
                {
                    if(step>=0)
                    {
                        tap.Active=false;frameCounts.Add(tap.timestamps.Count);
                        if(tap.timestamps.Count>0)startLatencies.Add(tap.timestamps[0]);
                        for(int i=0;i<tap.timestamps.Count;i++)
                        {
                            lines.Add(step+","+i+","+tap.timestamps[i].ToString("F4",System.Globalization.CultureInfo.InvariantCulture)+","+tap.values[i].ToString("F6",System.Globalization.CultureInfo.InvariantCulture));
                            if(i>0)allIntervals.Add(tap.timestamps[i]-tap.timestamps[i-1]);
                        }
                    }
                    step++;
                    if(step<12)
                    {
                        tap.Reset();Fire(run,step%2==0?"OnMouseEnter":"OnMouseLeave",EventArgs.Empty);return;
                    }
                    phase.Stop();tap.Active=false;
                    var fs=typeof(MainForm).GetField("frameScheduler",BindingFlags.Instance|BindingFlags.NonPublic);if(fs!=null){var clock=fs.GetValue(f);var ct=clock.GetType();Console.WriteLine("SCHEDULER_REFRESH "+ct.GetProperty("DisplayRefreshHz").GetValue(clock,null)+" PERIOD "+ct.GetProperty("MotionInterval").GetValue(clock,null)+" HIGH_RES "+ct.GetProperty("HighResolutionAvailable").GetValue(clock,null)+" ACTIVE_AFTER_MOTION "+ct.GetProperty("ActiveClients").GetValue(clock,null));}
                    Console.WriteLine("FRAMES_MEDIAN "+Median(frameCounts).ToString("F2"));
                    Console.WriteLine("PAINT_INTERVAL_MEDIAN_MS "+Median(allIntervals).ToString("F3"));
                    Console.WriteLine("PAINT_INTERVAL_P95_MS "+P95(allIntervals).ToString("F3"));
                    Console.WriteLine("FIRST_PAINT_P95_MS "+P95(startLatencies).ToString("F3"));
                    File.WriteAllLines(args[0],lines.ToArray());
                    var resize=new List<double>();var split=new List<double>();var tgl=new List<double>();var append=new List<double>();
                    var bench=Stopwatch.StartNew();var sf=typeof(MainForm).GetField("UiScale",BindingFlags.Static|BindingFlags.NonPublic);float scale=sf==null?1f:(float)sf.GetValue(null);
                    for(int i=0;i<36;i++)
                    {
                        long a=Stopwatch.GetTimestamp();f.ClientSize=new Size((int)Math.Round((900+(i%12)*12)*scale),(int)Math.Round((690+(i%6)*6)*scale));f.Update();Application.DoEvents();
                        resize.Add(Ms(Stopwatch.GetTimestamp()-a));
                    }
                    var sp=Split(f);f.ClientSize=new Size((int)Math.Round(1040*scale),(int)Math.Round(710*scale));Application.DoEvents();
                    for(int i=0;i<36;i++)
                    {
                        long a=Stopwatch.GetTimestamp();sp.SplitterDistance=(int)Math.Round((355+(i%12)*12)*scale);f.Update();Application.DoEvents();split.Add(Ms(Stopwatch.GetTimestamp()-a));
                    }
                    for(int i=0;i<4;i++)
                    {
                        long a=Stopwatch.GetTimestamp();theme.PerformClick();f.Update();Application.DoEvents();tgl.Add(Ms(Stopwatch.GetTimestamp()-a));
                    }
                    log.Text="";int scrollBefore=logTap.Paints;
                    var appendMethod=typeof(MainForm).GetMethod("Append",BindingFlags.Instance|BindingFlags.NonPublic);
                    for(int i=0;i<120;i++)
                    {
                        long a=Stopwatch.GetTimestamp();appendMethod.Invoke(f,new object[]{"[fixture] Native log line "+i+" with a reproducible wrapped message for scroll performance."});f.Update();Application.DoEvents();
                        append.Add(Ms(Stopwatch.GetTimestamp()-a));
                    }
                    Console.WriteLine("RESIZE_MEDIAN_MS "+Median(resize).ToString("F3")+" P95 "+P95(resize).ToString("F3"));
                    Console.WriteLine("SPLIT_MEDIAN_MS "+Median(split).ToString("F3")+" P95 "+P95(split).ToString("F3"));
                    Console.WriteLine("THEME_MEDIAN_MS "+Median(tgl).ToString("F3")+" P95 "+P95(tgl).ToString("F3"));
                    Console.WriteLine("APPEND_MEDIAN_MS "+Median(append).ToString("F3")+" P95 "+P95(append).ToString("F3")+" SCROLL_PAINTS "+(logTap.Paints-scrollBefore));
                    log.Text="";int burstPaint0=logTap.Paints;var burstClock=Stopwatch.StartNew();
                    Exception writerError=null;
                    var writer=new System.Threading.Thread(delegate(){
                        try{for(int i=0;i<600;i++)appendMethod.Invoke(f,new object[]{"BURST "+i.ToString("0000")});}
                        catch(Exception ex){writerError=ex;}
                    });
                    writer.IsBackground=true;writer.Start();
                    while(burstClock.ElapsedMilliseconds<10000)
                    {
                        Application.DoEvents();
                        if(!writer.IsAlive&&log.Text.EndsWith("BURST 0599"+Environment.NewLine))break;
                        System.Threading.Thread.Sleep(1);
                    }
                    writer.Join(1000);Application.DoEvents();f.Update();
                    if(writerError!=null)throw writerError;
                    var expected=new System.Text.StringBuilder();for(int i=0;i<600;i++)expected.AppendLine("BURST "+i.ToString("0000"));
                    if(log.Text!=expected.ToString())throw new Exception("async log burst lost or reordered lines");
                    Console.WriteLine("ASYNC_BURST_MS "+burstClock.Elapsed.TotalMilliseconds.ToString("F3")+" SCROLL_PAINTS "+(logTap.Paints-burstPaint0)+" LINES 600");
                    Console.WriteLine("BENCH_WALL_MS "+bench.ElapsedMilliseconds+" CPU_MS "+process.TotalProcessorTime.TotalMilliseconds.ToString("F0"));
                    Application.ExitThread();
                };
                phase.Start();Application.Run();
            }
        }
    }
}