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
            // The redesigned layout places Precise on its own row, rather than to the right
            // of the format selector. Test actual client-space bounds, including nested parents.
            // Give WinForms the real window handles/layout without showing a window on the desktop.
            f.ShowInTaskbar=false; f.StartPosition=FormStartPosition.Manual; f.Location=new Point(-12000,-12000);
            f.Show(); f.Location=new Point(-12000,-12000); f.PerformLayout(); Application.DoEvents();
            var whole = f.RectangleToScreen(f.ClientRectangle);
            var preciseRect = check.Parent.RectangleToScreen(check.Bounds);
            Check(whole.Contains(preciseRect), "Precise UI control is clipped");
            foreach (Control peer in new Control[]{mode, format, layout})
            {
                var overlap = Rectangle.Intersect(preciseRect, peer.Parent.RectangleToScreen(peer.Bounds));
                Check(overlap.Width == 0 || overlap.Height == 0, "Precise UI control overlaps a peer");
            }
            Console.WriteLine("LAUNCHER_PRECISE_CONTRACT_PASS");
        }
    }
}
