using System;
using System.Reflection;
using System.Windows.Forms;
using System.Drawing;
using ASMRAutoTrimmer;

public static class LauncherPreciseContract
{
    sealed class QuietForm:MainForm { protected override bool ShowWithoutActivation { get { return true; } } }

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
        using (var f=new QuietForm())
        {
            Check(typeof(MainForm).GetField("nextgenPreciseCheck",BindingFlags.NonPublic|BindingFlags.Instance)==null,"retired Precise control still exists");
            Check(typeof(MainForm).GetField("processingModeBox",BindingFlags.NonPublic|BindingFlags.Instance)==null,"legacy mode picker still exists");
            var format=Field<ComboBox>(f,"outputFormatBox");var layout=Field<ComboBox>(f,"outputModeBox");
            Field<TextBox>(f,"inputBox").Text=@"C:\test input\a.wav";Field<TextBox>(f,"outputBox").Text=@"C:\test output";
            var snapshot=Args(f);Check(snapshot.Contains("--mode nextgen --format flac --output-layout tracks")&&!snapshot.Contains("--nextgen-precise"),"fixed ordinary NextGen command");
            format.SelectedIndex=1;layout.SelectedIndex=2;
            Check(Args(f).Contains("--mode nextgen --format wav --output-layout both")&&!Args(f).Contains("--nextgen-precise"),"other controls altered ordinary mode");
            Console.WriteLine("LAUNCHER_PRECISE_REMOVED_CONTRACT_PASS");
        }
    }
}
