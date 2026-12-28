using System;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Windows.Forms;
using ASMRAutoTrimmer;
public static class DropdownVisual
{
    sealed class QuietForm:MainForm{protected override bool ShowWithoutActivation{get{return true;}}}
    [StructLayout(LayoutKind.Sequential)]struct Rect{public int left,top,right,bottom;public Rectangle Value{get{return Rectangle.FromLTRB(left,top,right,bottom);}}}
    [StructLayout(LayoutKind.Sequential)]struct ComboInfo{public int size;public Rect item,button;public uint buttonState;public IntPtr combo,edit,list;}
    [DllImport("user32.dll")]static extern bool GetComboBoxInfo(IntPtr hwnd,ref ComboInfo info);
    [DllImport("user32.dll")]static extern bool GetWindowRect(IntPtr hwnd,out Rect rect);
    [DllImport("user32.dll")]static extern bool PrintWindow(IntPtr hwnd,IntPtr dc,uint flags);
    [DllImport("user32.dll")]static extern int GetWindowLong(IntPtr hwnd,int index);
    [DllImport("user32.dll")]static extern bool IsWindowVisible(IntPtr hwnd);
    [DllImport("user32.dll")]static extern int GetGuiResources(IntPtr proc,uint flags);
    [DllImport("user32.dll",EntryPoint="SendMessageW")]static extern IntPtr SendMessage(IntPtr hwnd,uint message,IntPtr w,IntPtr l);
    static void Key(IntPtr hwnd,int key){SendMessage(hwnd,0x0100,new IntPtr(key),new IntPtr(1));SendMessage(hwnd,0x0101,new IntPtr(key),new IntPtr(unchecked((int)0xC0000001)));Pump(20);}
    static IntPtr MousePoint(int x,int y){return new IntPtr((y<<16)|(x&0xffff));}
    static ComboInfo Info(ComboBox combo){var info=new ComboInfo();info.size=Marshal.SizeOf(typeof(ComboInfo));Check(GetComboBoxInfo(combo.Handle,ref info),"GetComboBoxInfo");return info;}
    static string EngineArgs(MainForm f){return (string)typeof(MainForm).GetMethod("CaptureEngineArguments",BindingFlags.Instance|BindingFlags.NonPublic).Invoke(f,new object[]{null,null,null});}
    [DllImport("gdi32.dll")]static extern IntPtr CreateRectRgn(int l,int t,int r,int b);
    [DllImport("user32.dll")]static extern int GetWindowRgn(IntPtr hwnd,IntPtr region);
    [DllImport("gdi32.dll")]static extern bool DeleteObject(IntPtr h);
    static T Field<T>(MainForm f,string n){return (T)typeof(MainForm).GetField(n,BindingFlags.Instance|BindingFlags.NonPublic).GetValue(f);}
    static void Check(bool pass,string detail){if(!pass)throw new Exception(detail);}
    static void Pump(int ms){var s=System.Diagnostics.Stopwatch.StartNew();while(s.ElapsedMilliseconds<ms){Application.DoEvents();System.Threading.Thread.Sleep(5);}}
    static Bitmap Capture(IntPtr hwnd,int width,int height)
    {
        var b=new Bitmap(width,height,PixelFormat.Format32bppArgb);
        using(var g=Graphics.FromImage(b)){g.Clear(Color.FromArgb(128,128,128));IntPtr dc=g.GetHdc();try{Check(PrintWindow(hwnd,dc,2),"PrintWindow");}finally{g.ReleaseHdc(dc);}}return b;
    }
    [STAThread]public static void Main(string[] args)
    {
        Application.EnableVisualStyles();Application.SetCompatibleTextRenderingDefault(false);
        using(var f=new QuietForm())
        {
            f.ShowInTaskbar=false;f.StartPosition=FormStartPosition.Manual;f.Location=new Point(-12000,-12000);f.Show();f.Location=new Point(-12000,-12000);Pump(50);
            Field<TextBox>(f,"inputBox").Text=@"C:\Audio\试听专辑";Field<TextBox>(f,"outputBox").Text=@"C:\Audio\试听专辑\_ASMR_processed";
            Field<TextBox>(f,"logBox").Text="[check] NVIDIA CUDA: OK\r\n[check] FFmpeg / ffprobe: OK\r\n";
            var combo=Field<ComboBox>(f,"outputModeBox");
            var theme=Field<Button>(f,"themeButton");
            foreach(bool light in new[]{false,true})
            {
                if(light)theme.PerformClick();
                foreach(string name in args.Length>1&&args[1]=="all"?new[]{"processingModeBox","outputModeBox","outputFormatBox"}:new[]{"outputModeBox"})
                {
                    combo=Field<ComboBox>(f,name);var before=combo.SelectedIndex;
                    Control face=null;foreach(Control child in combo.Parent.Controls)if(child.GetType().Name=="ComboChevron")face=child;
                    Check(face!=null,"face missing");face.GetType().GetMethod("OnClick",BindingFlags.Instance|BindingFlags.NonPublic).Invoke(face,new object[]{EventArgs.Empty});
                    Pump(70);
                    var ci=new ComboInfo();ci.size=Marshal.SizeOf(typeof(ComboInfo));Check(GetComboBoxInfo(combo.Handle,ref ci),"GetComboBoxInfo");
                    Check(combo.DroppedDown&&IsWindowVisible(ci.list),"native popup not open");
                    Rect r;Check(GetWindowRect(ci.list,out r),"rect");
                    var rr=r.Value;var fr=combo.Parent.RectangleToScreen(combo.Parent.ClientRectangle);
                    string tag=(light?"light-":"dark-")+name;
                    if(args.Length>1&&args[1]=="all"){
                        Check(rr.Left==fr.Left&&rr.Width==fr.Width&&rr.Top-fr.Bottom>0&&rr.Top-fr.Bottom<=8,"popup not aligned with field");
                        IntPtr region=CreateRectRgn(0,0,rr.Width,rr.Height);try{Check(GetWindowRgn(ci.list,region)>0,"popup rounding region missing");}finally{DeleteObject(region);}
                    }
                    Console.WriteLine(tag+" popup="+rr+" field="+fr+" style="+GetWindowLong(ci.list,-16).ToString("X")+" ex="+GetWindowLong(ci.list,-20).ToString("X"));
                    using(var popup=Capture(ci.list,rr.Width,rr.Height))
                    {
                        popup.Save(System.IO.Path.Combine(args[0],tag+"-popup.png"),ImageFormat.Png);
                        using(var main=Capture(f.Handle,f.Width,f.Height))
                        using(var g=Graphics.FromImage(main))
                        {
                            Rect window;Check(GetWindowRect(f.Handle,out window),"main rect");
                            // Both images are native PrintWindow captures of the actual HWNDs,
                            // composed by their actual screen positions, with the Win32 popup region.
                            int x=rr.Left-window.left;
                            int y=rr.Top-window.top;
                            var h=CreateRectRgn(0,0,rr.Width,rr.Height);
                            try{
                                if(GetWindowRgn(ci.list,h)>0){using(var reg=Region.FromHrgn(h)){reg.Translate(x,y);g.SetClip(reg,CombineMode.Intersect);g.DrawImageUnscaled(popup,x,y);g.ResetClip();}}
                                else g.DrawImageUnscaled(popup,x,y);
                            }finally{DeleteObject(h);}
                            main.Save(System.IO.Path.Combine(args[0],tag+"-context.png"),ImageFormat.Png);
                        }
                    }
                    combo.DroppedDown=false;Pump(30);Check(combo.SelectedIndex==before,"opening changed selection");Check(!combo.DroppedDown,"popup did not close");
                }
            }
            // Native ComboLBox mouse selection, targeted only to this HWND.
            combo=Field<ComboBox>(f,"outputModeBox");
            combo.SelectedIndex=0;int commits=0;combo.SelectionChangeCommitted+=delegate{commits++;};
            combo.DroppedDown=true;Pump(40);
            var info=Info(combo);
            int xx=20,yy=combo.ItemHeight+combo.ItemHeight/2;
            SendMessage(info.list,0x0200,IntPtr.Zero,MousePoint(xx,yy));
            SendMessage(info.list,0x0201,new IntPtr(1),MousePoint(xx,yy));
            SendMessage(info.list,0x0202,IntPtr.Zero,MousePoint(xx,yy));
            Pump(35);
            Console.WriteLine("MOUSE index="+combo.SelectedIndex+" open="+combo.DroppedDown+" committed="+commits);
            Check(combo.SelectedIndex==1&&!combo.DroppedDown&&commits>0&&EngineArgs(f).Contains("--output-layout album"),"native mouse selection or engine mapping failed");
            combo.SelectedIndex=0;
            Key(combo.Handle,0x73); // F4
            Check(combo.DroppedDown,"F4 did not open");
            Key(combo.Handle,0x28); // down
            Key(combo.Handle,0x1B); // Esc
            Console.WriteLine("ESC index="+combo.SelectedIndex+" open="+combo.DroppedDown);
            Check(combo.SelectedIndex==1&&!combo.DroppedDown,"native Escape semantics after Down changed");combo.SelectedIndex=0;Key(combo.Handle,0x73);Check(combo.DroppedDown,"F4 reopen");Key(combo.Handle,0x1B);Check(combo.SelectedIndex==0&&!combo.DroppedDown,"Escape without navigation failed");
            Key(combo.Handle,0x73);Check(combo.DroppedDown,"F4 reopen");
            Key(combo.Handle,0x28);Key(combo.Handle,0x0D); // Enter
            Console.WriteLine("ENTER index="+combo.SelectedIndex+" open="+combo.DroppedDown+" committed="+commits);
            Check(combo.SelectedIndex==1&&!combo.DroppedDown&&EngineArgs(f).Contains("--output-layout album"),"native keyboard selection or engine mapping failed");
            if(args.Length>1&&args[1]=="all")
            {
                var process=System.Diagnostics.Process.GetCurrentProcess();
                int gdi0=GetGuiResources(process.Handle,0),user0=GetGuiResources(process.Handle,1);
                for(int i=0;i<40;i++){combo.DroppedDown=true;Application.DoEvents();Check(combo.DroppedDown,"open cycle");combo.DroppedDown=false;Application.DoEvents();Check(!combo.DroppedDown,"close cycle");}
                GC.Collect();GC.WaitForPendingFinalizers();Application.DoEvents();
                int gdi1=GetGuiResources(process.Handle,0),user1=GetGuiResources(process.Handle,1);
                Console.WriteLine("REOPEN_40 GDI "+gdi0+"->"+gdi1+" USER "+user0+"->"+user1);
                Check(gdi1<=gdi0+4&&user1<=user0+4,"GUI resources grew across repeated openings");
            }
            Console.WriteLine("NATIVE_DROPDOWN_VISUAL_PASS");
        }
    }
}
