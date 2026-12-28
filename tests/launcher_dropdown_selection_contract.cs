using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Imaging;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Windows.Forms;
using ASMRAutoTrimmer;

// Replay real incremental WM_DRAWITEM notifications into a persistent bitmap.
// The production OnDrawItem handler is invoked again with the SAME native
// index/state, before CB_GETCURSEL can advance. No full-window screenshot is
// taken during a hover sweep, since a full repaint would mask the stale-pixel bug.
public static class DropdownSelectionContract
{
    sealed class QuietForm:MainForm{protected override bool ShowWithoutActivation{get{return true;}}}
    [StructLayout(LayoutKind.Sequential)]struct Rect{public int left,top,right,bottom;}
    [StructLayout(LayoutKind.Sequential)]struct ComboInfo{public int size;public Rect item,button;public uint buttonState;public IntPtr combo,edit,list;}
    [DllImport("user32.dll")]static extern bool GetComboBoxInfo(IntPtr hwnd,ref ComboInfo info);
    [DllImport("user32.dll")]static extern bool GetWindowRect(IntPtr hwnd,out Rect rect);
    [DllImport("user32.dll")]static extern bool PrintWindow(IntPtr hwnd,IntPtr dc,uint flags);
    [DllImport("user32.dll",EntryPoint="SendMessageW")]static extern IntPtr SendMessage(IntPtr hwnd,uint message,IntPtr w,IntPtr l);
    static void Pump(int ms){var s=System.Diagnostics.Stopwatch.StartNew();while(s.ElapsedMilliseconds<ms){Application.DoEvents();System.Threading.Thread.Sleep(2);}}
    static T Field<T>(MainForm f,string name){return (T)typeof(MainForm).GetField(name,BindingFlags.Instance|BindingFlags.NonPublic).GetValue(f);}
    static void Check(bool b,string why){if(!b)throw new Exception(why);}
    static IntPtr XY(int x,int y){return new IntPtr((y<<16)|(x&65535));}
    static IntPtr List(ComboBox c){var i=new ComboInfo();i.size=Marshal.SizeOf(typeof(ComboInfo));Check(GetComboBoxInfo(c.Handle,ref i),"info");return i.list;}
    static Bitmap Capture(IntPtr list){Rect r;Check(GetWindowRect(list,out r),"rect");var b=new Bitmap(r.right-r.left,r.bottom-r.top);using(var g=Graphics.FromImage(b)){var dc=g.GetHdc();try{Check(PrintWindow(list,dc,2),"print");}finally{g.ReleaseHdc(dc);}}return b;}
    static int Markers(Bitmap b,int count,int h,bool light)
    {
        int mask=0;
        for(int row=0;row<count;row++)
        {
            int pixels=0;int y0=1+row*h+h/2-7;
            for(int y=y0;y<y0+15&&y<b.Height;y++)for(int x=b.Width-28;x<b.Width-8;x++)
            {var p=b.GetPixel(x,y);if(light?p.R<100&&p.G<100&&p.B<100:p.R>180&&p.G>180&&p.B>180)pixels++;}
            if(pixels>=6)mask|=1<<row;
        }
        return mask;
    }
    static int Highlights(Bitmap b,int count,int h,bool light)
    {
        int mask=0;
        for(int row=0;row<count;row++)
        {
            var p=b.GetPixel(9,1+row*h+h/2);
            if(light?p.R>=210&&p.R<=247:p.R>=46&&p.R<=90)mask|=1<<row;
        }
        return mask;
    }
    static string Bits(int mask){return Convert.ToString(mask,2);}
    static int OneCount(int n){int k=0;for(;n!=0;n>>=1)k+=n&1;return k;}
    [STAThread]public static void Main(string[] args)
    {
        bool candidate=args[1]=="candidate";
        int phases=0,duplicateChecks=0,duplicateHighlights=0,wrongChecks=0,wrongHighlights=0;
        Application.EnableVisualStyles();Application.SetCompatibleTextRenderingDefault(false);
        foreach(bool light in new[]{false,true})
        foreach(string name in new[]{"processingModeBox","outputModeBox","outputFormatBox"})
        for(int initial=0;initial<(name=="outputFormatBox"?4:3);initial++)
        {
            // One fresh form per initial value; the offscreen harness does not
            // own global focus/capture, so don't carry a synthetic popup click
            // or keyboard capture into another independently measured case.
            using(var f=new QuietForm())
            {
                f.ShowInTaskbar=false;f.StartPosition=FormStartPosition.Manual;f.Location=new Point(-12000,-12000);f.Show();f.Location=new Point(-12000,-12000);Pump(25);
                if(light)Field<Button>(f,"themeButton").PerformClick();
                var c=Field<ComboBox>(f,name);
                int rowHeight=c.ItemHeight,count=c.Items.Count,width=c.Parent.Width;
                c.SelectedIndex=initial;
                using(var bitmap=new Bitmap(width,count*rowHeight+2))
                {
                    using(var clear=Graphics.FromImage(bitmap))clear.Clear(Color.FromArgb(light?255:37,light?255:37,light?255:37));
                    bool replay=false;int actualDraws=0;
                    DrawItemEventHandler tap=delegate(object sender,DrawItemEventArgs e)
                    {
                        if(replay||e.Index<0||(e.State&DrawItemState.ComboBoxEdit)!=0)return;
                        replay=true;actualDraws++;
                        try
                        {
                            using(var g=Graphics.FromImage(bitmap))
                            {
                                var r=new Rectangle(1,1+e.Index*rowHeight,width-2,rowHeight);
                                var copy=new DrawItemEventArgs(g,c.Font,r,e.Index,e.State);
                                typeof(ComboBox).GetMethod("OnDrawItem",BindingFlags.Instance|BindingFlags.NonPublic).Invoke(c,new object[]{copy});
                            }
                            if(name=="outputModeBox"&&initial==0&&!light)
                                Console.WriteLine("INCREMENT row="+e.Index+" flags="+e.State+" live="+c.SelectedIndex+" checks="+Bits(Markers(bitmap,count,rowHeight,light))+" highlight="+Bits(Highlights(bitmap,count,rowHeight,light)));
                        }
                        finally{replay=false;}
                    };
                    c.DrawItem+=tap;
                    try
                    {
                        Control face=null;foreach(Control child in c.Parent.Controls)if(child.GetType().Name=="ComboChevron")face=child;
                        Check(face!=null,"native menu face absent");
                        face.GetType().GetMethod("OnClick",BindingFlags.Instance|BindingFlags.NonPublic).Invoke(face,new object[]{EventArgs.Empty});
                        Pump(30);Check(c.DroppedDown,"native menu did not open "+name+" initial="+initial+" light="+light);var list=List(c);
                        var path=new List<int>();for(int i=0;i<count;i++)path.Add(i);for(int i=count-1;i>=0;i--)path.Add(i);
                        foreach(int row in path)
                        {
                            SendMessage(list,0x0200,IntPtr.Zero,XY(20,1+rowHeight*row+rowHeight/2));Pump(7);
                            int marks=Markers(bitmap,count,rowHeight,light),highlight=Highlights(bitmap,count,rowHeight,light);
                            phases++;if(OneCount(marks)>1)duplicateChecks++;if(OneCount(highlight)>1)duplicateHighlights++;
                            if(marks!=(1<<initial))wrongChecks++;if(highlight!=(1<<row))wrongHighlights++;
                            if(name=="outputModeBox"&&initial==0&&row==count-1)
                                bitmap.Save(System.IO.Path.Combine(args[0],(light?"light":"dark")+"-incremental.png"),ImageFormat.Png);
                            if(candidate)Check(marks==(1<<initial)&&highlight==(1<<row),"stale selection mark or hover fill "+name+" initial="+initial+" row="+row+" checks="+Bits(marks)+" highlight="+Bits(highlight));
                        }
                        Check(actualDraws>=count,"no incremental draw coverage");
                        // Real native screenshot only AFTER the complete sweep.
                        using(var native=Capture(list))
                        {
                            if(candidate)Check(Markers(native,count,rowHeight,light)==(1<<initial),"native full paint marker mismatch");
                            if(name=="outputModeBox"&&initial==0)native.Save(System.IO.Path.Combine(args[0],(light?"light":"dark")+"-native-final.png"),ImageFormat.Png);
                        }
                        if(candidate&&name=="outputModeBox"&&initial==0)
                        {
                            SendMessage(list,0x0200,IntPtr.Zero,XY(20,1+rowHeight*(count-1)+rowHeight/2));Pump(15);
                            using(var nativeHover=Capture(list))
                            {
                                Check(Markers(nativeHover,count,rowHeight,light)==1&&Highlights(nativeHover,count,rowHeight,light)==1<<(count-1),"real hover popup did not separate checked from hovered");
                                nativeHover.Save(System.IO.Path.Combine(args[0],(light?"light":"dark")+"-native-hover-last.png"),ImageFormat.Png);
                            }
                        }
                        c.DroppedDown=false;Pump(15);
                    }
                    finally{c.DrawItem-=tap;if(c.DroppedDown)c.DroppedDown=false;}
                }
            }
            Application.DoEvents();
        }
        Console.WriteLine("PHASES "+phases+" DUPLICATE_CHECKS "+duplicateChecks+" DUPLICATE_HIGHLIGHTS "+duplicateHighlights+" WRONG_CHECKS "+wrongChecks+" WRONG_HIGHLIGHTS "+wrongHighlights);
        if(candidate)Check(duplicateChecks==0&&duplicateHighlights==0&&wrongChecks==0&&wrongHighlights==0,"candidate has stale pixels");
        else Check(duplicateChecks>0&&duplicateHighlights>0,"baseline defect not reproduced");
        Console.WriteLine(candidate?"DROPDOWN_SELECTION_CONTRACT_PASS":"BASELINE_STALE_PIXELS_REPRODUCED");
    }
}