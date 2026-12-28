using System;
using System.Reflection;
using System.Windows.Forms;
using System.Drawing;
using ASMRAutoTrimmer;

public static class LauncherPreciseContract
{
    static T Field<T>(MainForm f,string n) where T:Control
    {
        return (T)typeof(MainForm).GetField(n,BindingFlags.NonPublic|BindingFlags.Instance).GetValue(f);
    }
    static string Args(MainForm f)
    {
        var m=typeof(MainForm).GetMethod("CaptureEngineArguments",BindingFlags.NonPublic|BindingFlags.Instance);
        return (string)m.Invoke(f,new object[]{null,null,null});
    }
    static void Check(bool pass,string msg) { if (!pass) throw new Exception(msg); }
    [STAThread]
    public static void Main()
    {
        Application.EnableVisualStyles();
        using (var f=new MainForm())
        {
            var check=Field<CheckBox>(f,"nextgenPreciseCheck");
            var mode=Field<ComboBox>(f,"processingModeBox");
            var format=Field<ComboBox>(f,"outputFormatBox");
            var layout=Field<ComboBox>(f,"outputModeBox");
            Field<TextBox>(f,"inputBox").Text=@"C:\test input\a.wav";
            Field<TextBox>(f,"outputBox").Text=@"C:\test output";
            f.PerformLayout();
            Check(mode.SelectedIndex==0 && check.Enabled && !check.Checked,"initial GUI state");
            Check(!Args(f).Contains("--nextgen-precise"),"default disabled");
            check.Checked=true;
            Check(Args(f).EndsWith(" --nextgen-precise"),"opt-in flag not passed");
            var snapshot=Args(f);
            format.SelectedIndex=1;layout.SelectedIndex=2;
            Check(Args(f).Contains("--format wav --output-layout both --nextgen-precise"),"other controls");
            Check(snapshot.Contains("--format flac --output-layout tracks --nextgen-precise"),"snapshot not constant");
            for(int i=1;i<3;i++)
            {
                mode.SelectedIndex=i;
                Check(!check.Enabled&&!check.Checked,"non-NextGen reset+disabled");
                check.Checked=true;
                Check(!Args(f).Contains("--nextgen-precise"),"non-NextGen must mask even if programmatically set");
                check.Checked=false;
            }
            mode.SelectedIndex=0;
            Check(check.Enabled&&!check.Checked&&!Args(f).Contains("--nextgen-precise"),"return to NextGen must require explicit opt-in");
            Check(check.Left>=format.Right && check.Right<=f.ClientSize.Width,"Precise UI control overlaps or is clipped");
            Console.WriteLine("LAUNCHER_PRECISE_CONTRACT_PASS");
        }
    }
}
