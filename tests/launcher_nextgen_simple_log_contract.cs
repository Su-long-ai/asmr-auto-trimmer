using System;
using System.Drawing;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Windows.Forms;
using ASMRAutoTrimmer;
public static class NextGenSimpleLogContract
{
    sealed class QuietForm:MainForm {protected override bool ShowWithoutActivation{get{return true;}}}
    [DllImport("user32.dll")]static extern bool PrintWindow(IntPtr hwnd,IntPtr dc,uint flags);
    static T Field<T>(MainForm f,string n){return (T)typeof(MainForm).GetField(n,BindingFlags.Instance|BindingFlags.NonPublic).GetValue(f);}
    static void Append(MainForm f,string line){typeof(MainForm).GetMethod("Append",BindingFlags.NonPublic|BindingFlags.Instance).Invoke(f,new object[]{line});}
    static void Check(bool ok,string why){if(!ok)throw new Exception(why);}
    static int Count(string text,string value){return text.Split(new string[]{value},StringSplitOptions.None).Length-1;}
    static void Pump(int ms){var clock=System.Diagnostics.Stopwatch.StartNew();while(clock.ElapsedMilliseconds<ms){Application.DoEvents();Thread.Sleep(5);}}
    static void Capture(MainForm f,string path){Pump(80);using(var bmp=new Bitmap(f.Width,f.Height))using(var g=Graphics.FromImage(bmp)){var dc=g.GetHdc();try{Check(PrintWindow(f.Handle,dc,2),"PrintWindow failed");}finally{g.ReleaseHdc(dc);}bmp.Save(path,System.Drawing.Imaging.ImageFormat.Png);}}
    static void Walk(Control c,ref int n){if(c is ComboBox){n++;foreach(var item in ((ComboBox)c).Items)Check(!item.ToString().Contains("Standard")&&!item.ToString().Contains("Aggressive")&&!item.ToString().Contains("旧流水线")&&!item.ToString().Contains("旧激进"),"legacy choice visible");}foreach(Control child in c.Controls)Walk(child,ref n);}
    [STAThread]public static void Main(string[] args){Application.EnableVisualStyles();Application.SetCompatibleTextRenderingDefault(false);using(var f=new QuietForm()){
        f.ShowInTaskbar=false;f.StartPosition=FormStartPosition.Manual;f.Location=new Point(-12000,-12000);f.Show();f.Location=new Point(-12000,-12000);Pump(80);
        int comboCount=0;Walk(f,ref comboCount);Check(comboCount==2,"only output controls should have dropdowns");
        var button=Field<Button>(f,"logDetailButton");var log=Field<TextBox>(f,"logBox");var raw=Field<StringBuilder>(f,"rawLog");var concise=Field<StringBuilder>(f,"simpleLog");
        Check(button.Text=="详细日志"&&log.Text.Contains("请选择音频")&&!log.Text.Contains("Runtime:"),"default simple view");
        string[] sample={"[processing] inference backend=directml","[processing] mode=nextgen format=flac","[raw] C:\\demo\\private\\track.wav","NextGen 完成: 示例.wav | KEEP 4 段 / 87.3% | 决策 2.1s + 渲染 1.3s","NextGen 无可保留连续好段: 短い音声.mp3","NextGen 失败: 失敗音声.wav: decoder error","[summary] ok=1 rejected=1 failed=1","[album] merging 1 successful track(s) -> sample.flac","[album] done: sample.flac; tracks=1 normalized=False","[done] 全部完成。","[processing] inference backend=directml","[processing] mode=nextgen format=flac","NextGen 完成: 二番.wav | KEEP 2 段 / 12.3% | 决策 1.0s + 渲染 0.2s","[summary] ok=1 rejected=0 failed=0","[done] 全部完成。"};
        foreach(var line in sample)Append(f,line);Pump(80);
        Check(Count(log.Text,"开始剪辑，正在识别并保留适合的音频片段…")==2,"expected one start per job");
        Check(log.Text.Contains("已处理：示例.wav · 保留 4 段 / 87.3%")&&log.Text.Contains("已处理：二番.wav · 保留 2 段 / 12.3%")&&log.Text.Contains("没有适合保留的片段：短い音声.mp3")&&log.Text.Contains("处理失败：失敗音声.wav，请查看详细日志。"),"Unicode track outcomes missing");
        Check(log.Text.Contains("成功 1 条，整轨舍弃 1 条，失败 1 条")&&log.Text.Contains("合并音频已保存")&&!log.Text.Contains("private")&&!log.Text.Contains("[summary]")&&!log.Text.Contains("decoder error"),"concise values missing or raw leaked");
        Capture(f,Path.Combine(args[0],"01-simple.png"));button.PerformClick();Pump(80);
        Check(button.Text=="简洁日志"&&log.Text==raw.ToString()&&log.Text.Contains("[raw] C:\\demo\\private\\track.wav")&&log.Text.Contains("NextGen 失败: 失敗音声.wav: decoder error")&&log.Text.Contains("[processing] inference backend=directml"),"detailed log not exact");
        Capture(f,Path.Combine(args[0],"02-detailed.png"));
        var t=new Thread(delegate(){for(int i=0;i<600;i++)Append(f,"[trace] background row "+i);Append(f,"[check-error] concrete reason");});t.Start();t.Join();Pump(500);
        Check(log.Text==raw.ToString()&&log.Text.Contains("background row 599")&&log.Text.Contains("concrete reason"),"background log lost while detail view open");
        button.PerformClick();Pump(80);Check(log.Text==concise.ToString()&&log.Text.Contains("操作失败")&&!log.Text.Contains("background row")&&!log.Text.Contains("concrete reason"),"collapse failed");
        button.PerformClick();Pump(80);Check(log.Text==raw.ToString(),"reopen not lossless");button.PerformClick();Field<Button>(f,"themeButton").PerformClick();Pump(80);Capture(f,Path.Combine(args[0],"03-light-simple.png"));
        Console.WriteLine("NEXTGEN_ONLY_AND_LOSSLESS_LOG_TOGGLE_PASS raw_chars="+raw.Length+" simple_chars="+concise.Length);
    }}
}
