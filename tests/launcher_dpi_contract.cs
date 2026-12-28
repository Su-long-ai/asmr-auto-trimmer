using System;
using System.Drawing;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Windows.Forms;
using ASMRAutoTrimmer;

public static class LauncherDpiContract
{
    sealed class QuietForm:MainForm{protected override bool ShowWithoutActivation{get{return true;}}}
    [DllImport("user32.dll")]static extern uint GetDpiForWindow(IntPtr hwnd);
    [DllImport("user32.dll")]static extern IntPtr GetWindowDpiAwarenessContext(IntPtr hwnd);
    [DllImport("user32.dll")]static extern int GetAwarenessFromDpiAwarenessContext(IntPtr context);
    [DllImport("user32.dll")]static extern IntPtr MonitorFromWindow(IntPtr hwnd,uint flags);
    [DllImport("shcore.dll")]static extern int GetScaleFactorForMonitor(IntPtr monitor,out int scale);
    [DllImport("dwmapi.dll")]static extern int DwmGetWindowAttribute(IntPtr hwnd,int attr,out Rect rect,int size);
    [StructLayout(LayoutKind.Sequential)]struct Rect{public int left,top,right,bottom;}
    static Control Find(Control parent,string text)
    {
        if(parent is Label && parent.Text==text)return parent;
        foreach(Control child in parent.Controls){var r=Find(child,text);if(r!=null)return r;}return null;
    }
    static void Check(bool value,string detail){if(!value)throw new Exception(detail);}
    [STAThread]public static void Main(string[] args)
    {
        Application.EnableVisualStyles();Application.SetCompatibleTextRenderingDefault(false);
        using(var f=new QuietForm())
        {
            f.ShowInTaskbar=false;f.StartPosition=FormStartPosition.Manual;f.Location=new Point(-12000,-12000);f.Show();f.Location=new Point(-12000,-12000);f.PerformLayout();Application.DoEvents();
            int dpi=(int)GetDpiForWindow(f.Handle),awareness=GetAwarenessFromDpiAwarenessContext(GetWindowDpiAwarenessContext(f.Handle)),scale;
            Check(GetScaleFactorForMonitor(MonitorFromWindow(f.Handle,2),out scale)==0,"monitor scale query");
            Rect physical;int hr=DwmGetWindowAttribute(f.Handle,9,out physical,Marshal.SizeOf(typeof(Rect)));
            var format=Find(f,"NextGen \u683c\u5f0f");Check(format!=null,"format label missing");
            int needed=TextRenderer.MeasureText(format.Text,format.Font,new Size(int.MaxValue,int.MaxValue),TextFormatFlags.SingleLine|TextFormatFlags.NoPadding).Width;
            Console.WriteLine("WINDOW_DPI "+dpi+" AWARENESS "+awareness+" MONITOR_SCALE_PERCENT "+scale+" CLIENT "+f.ClientSize.Width+"x"+f.ClientSize.Height+" WINDOW "+f.Width+"x"+f.Height+" PHYSICAL_FRAME_HRESULT "+hr+" PHYSICAL_FRAME "+(physical.right-physical.left)+"x"+(physical.bottom-physical.top)+" FONT_BOX "+needed+"/"+format.Width);
            if(args.Length>0&&args[0]=="candidate")
            {
                Check(awareness==1,"manifest did not select system-aware native rendering");
                Check(dpi==Math.Round(scale*96/100.0),"native window DPI differs from this monitor's scale");
                Check(Math.Abs(f.ClientSize.Width-Math.Round(1040*dpi/96.0))<=1&&Math.Abs(f.ClientSize.Height-Math.Round(710*dpi/96.0))<=1,"logical client dimensions");
                Check(format.Width>=needed,"default format label clipped");
                f.Size=f.MinimumSize;f.PerformLayout();Application.DoEvents();Check(format.Width>=needed,"minimum format label clipped");
                Console.WriteLine("NATIVE_DPI_CONTRACT_PASS");
            }
        }
    }
}
