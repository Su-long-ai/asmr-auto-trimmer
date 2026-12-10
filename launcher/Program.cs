using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Threading.Tasks;
using System.Windows.Forms;

[assembly: System.Reflection.AssemblyTitle("ASMR Auto Trimmer")]
[assembly: System.Reflection.AssemblyDescription("Preference-trained automatic ASMR ear-licking trimmer")]
[assembly: System.Reflection.AssemblyCompany("Su-long-ai")]
[assembly: System.Reflection.AssemblyProduct("ASMR Auto Trimmer")]
[assembly: System.Reflection.AssemblyVersion("0.7.0.0")]
[assembly: System.Reflection.AssemblyFileVersion("0.7.0.0")]

namespace ASMRAutoTrimmer
{
    public class MainForm : Form
    {
        const string AppVersion = "0.7.0";
        const string RuntimeUrl = "https://github.com/Su-long-ai/asmr-auto-trimmer/releases/download/v0.7.0/runtime-v0.7.0.zip";

        readonly string RuntimeRoot;
        readonly TextBox inputBox = new TextBox();
        readonly TextBox outputBox = new TextBox();
        readonly TextBox logBox = new TextBox();
        readonly CheckBox cpuCheck = new CheckBox();
        readonly Button runButton = new Button();
        readonly Button setupButton = new Button();
        readonly Button openButton = new Button();
        readonly Label status = new Label();

        public MainForm()
        {
            RuntimeRoot = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "ASMR-Auto-Trimmer",
                AppVersion
            );

            Text = "ASMR Auto Trimmer v" + AppVersion;
            Width = 820;
            Height = 590;
            StartPosition = FormStartPosition.CenterScreen;
            MinimumSize = new Size(760, 520);
            Font = new Font("Microsoft YaHei UI", 9F);

            var title = new Label();
            title.Text = "ASMR Auto Trimmer · v0.7.0 · Boundary Refiner";
            title.Font = new Font(Font.FontFamily, 15F, FontStyle.Bold);
            title.AutoSize = true;
            title.Left = 22;
            title.Top = 18;
            Controls.Add(title);

            var subtitle = new Label();
            subtitle.Text = "RC：v0.6 Residual Guard + shrink-only Boundary Refiner；只缩短已有 V13 删除窗。";
            subtitle.AutoSize = true;
            subtitle.Left = 24;
            subtitle.Top = 52;
            Controls.Add(subtitle);

            AddLabel("输入", 24, 92);
            inputBox.Left = 80; inputBox.Top = 88; inputBox.Width = 545;
            Controls.Add(inputBox);

            var fileBtn = new Button();
            fileBtn.Text = "选择音频";
            fileBtn.Left = 635; fileBtn.Top = 86; fileBtn.Width = 72;
            fileBtn.Click += delegate { PickFile(); };
            Controls.Add(fileBtn);

            var folderBtn = new Button();
            folderBtn.Text = "选择专辑";
            folderBtn.Left = 711; folderBtn.Top = 86; folderBtn.Width = 72;
            folderBtn.Click += delegate { PickAlbum(); };
            Controls.Add(folderBtn);

            AddLabel("输出", 24, 132);
            outputBox.Left = 80; outputBox.Top = 128; outputBox.Width = 627;
            Controls.Add(outputBox);

            var outBtn = new Button();
            outBtn.Text = "浏览";
            outBtn.Left = 711; outBtn.Top = 126; outBtn.Width = 72;
            outBtn.Click += delegate { PickOutput(); };
            Controls.Add(outBtn);

            cpuCheck.Text = "v0.7.0 RC 需要 NVIDIA CUDA GPU";
            cpuCheck.Left = 80; cpuCheck.Top = 166; cpuCheck.AutoSize = true;
            cpuCheck.Enabled = false;
            Controls.Add(cpuCheck);

            setupButton.Text = "安装 / 检查运行环境";
            setupButton.Left = 80; setupButton.Top = 202; setupButton.Width = 170; setupButton.Height = 34;
            setupButton.Click += delegate { StartWork(true); };
            Controls.Add(setupButton);

            runButton.Text = "开始处理";
            runButton.Left = 262; runButton.Top = 202; runButton.Width = 140; runButton.Height = 34;
            runButton.Font = new Font(Font.FontFamily, 10F, FontStyle.Bold);
            runButton.Click += delegate { StartWork(false); };
            Controls.Add(runButton);

            openButton.Text = "打开输出目录";
            openButton.Left = 414; openButton.Top = 202; openButton.Width = 140; openButton.Height = 34;
            openButton.Click += delegate { OpenOutput(); };
            Controls.Add(openButton);

            status.Text = "状态：就绪";
            status.Left = 568; status.Top = 211; status.AutoSize = true;
            Controls.Add(status);

            logBox.Left = 24; logBox.Top = 254; logBox.Width = 759; logBox.Height = 285;
            logBox.Multiline = true;
            logBox.ScrollBars = ScrollBars.Both;
            logBox.ReadOnly = true;
            logBox.WordWrap = false;
            logBox.Font = new Font("Consolas", 9F);
            logBox.Anchor = AnchorStyles.Top | AnchorStyles.Bottom | AnchorStyles.Left | AnchorStyles.Right;
            Controls.Add(logBox);

            Append("Runtime: " + RuntimeRoot);
            Append("首次安装会下载 Python、CUDA PyTorch、M2D-CLAP、CLAP、faster-whisper、VoiceCLAP 等固定版本模型。");
            Append("之后处理均在本地完成，不上传源音频。");
        }

        void AddLabel(string text, int x, int y)
        {
            var l = new Label();
            l.Text = text;
            l.Left = x; l.Top = y; l.AutoSize = true;
            Controls.Add(l);
        }

        void PickFile()
        {
            using (var d = new OpenFileDialog())
            {
                d.Filter = "Audio|*.wav;*.flac;*.mp3;*.m4a;*.aac;*.ogg;*.opus;*.wma;*.alac|All files|*.*";
                if (d.ShowDialog(this) == DialogResult.OK)
                {
                    inputBox.Text = d.FileName;
                    if (String.IsNullOrWhiteSpace(outputBox.Text))
                        outputBox.Text = Path.Combine(Path.GetDirectoryName(d.FileName), "_ASMR_processed");
                }
            }
        }

        void PickAlbum()
        {
            using (var d = new FolderBrowserDialog())
            {
                d.Description = "选择一个专辑/音频文件夹";
                if (d.ShowDialog(this) == DialogResult.OK)
                {
                    inputBox.Text = d.SelectedPath;
                    if (String.IsNullOrWhiteSpace(outputBox.Text))
                        outputBox.Text = Path.Combine(d.SelectedPath, "_ASMR_processed");
                }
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

        void SetBusy(bool busy, string message)
        {
            if (InvokeRequired)
            {
                BeginInvoke(new Action<bool, string>(SetBusy), busy, message);
                return;
            }
            runButton.Enabled = !busy;
            setupButton.Enabled = !busy;
            status.Text = "状态：" + message;
        }

        void Append(string line)
        {
            if (InvokeRequired)
            {
                BeginInvoke(new Action<string>(Append), line);
                return;
            }
            logBox.AppendText(line + Environment.NewLine);
            logBox.SelectionStart = logBox.TextLength;
            logBox.ScrollToCaret();
        }

        void StartWork(bool setupOnly)
        {
            if (!setupOnly)
            {
                if (String.IsNullOrWhiteSpace(inputBox.Text) || (!File.Exists(inputBox.Text) && !Directory.Exists(inputBox.Text)))
                {
                MessageBox.Show(this, "请先选择有效的音频文件或专辑文件夹。", "ASMR Auto Trimmer");
                    return;
                }
                if (String.IsNullOrWhiteSpace(outputBox.Text))
                {
                MessageBox.Show(this, "请选择输出目录。", "ASMR Auto Trimmer");
                    return;
                }
            }

            SetBusy(true, setupOnly ? "检查环境..." : "处理中...");
            Task.Factory.StartNew(delegate
            {
                try
                {
                    EnsureRuntimeFiles();
                    RunSetup();
                    if (!setupOnly) RunEngine();
                    Append(setupOnly ? "[done] 运行环境已准备好。" : "[done] 全部完成。");
                    SetBusy(false, "就绪");
                }
                catch (Exception ex)
                {
                    Append("[error] " + ex.Message);
                    SetBusy(false, "失败");
                    BeginInvoke(new Action(delegate
                    {
                        MessageBox.Show(this, ex.Message, "ASMR Auto Trimmer - Error", MessageBoxButtons.OK, MessageBoxIcon.Error);
                    }));
                }
            });
        }

        void EnsureRuntimeFiles()
        {
            var setup = Path.Combine(RuntimeRoot, "setup.ps1");
            var engine = Path.Combine(RuntimeRoot, "engine.py");
            if (File.Exists(setup) && File.Exists(engine)) return;

                Append("[bootstrap] 下载 runtime-v" + AppVersion + ".zip ...");
            Directory.CreateDirectory(RuntimeRoot);
            var zip = Path.Combine(Path.GetTempPath(), "asmr-auto-trimmer-runtime-" + AppVersion + ".zip");
            if (File.Exists(zip)) File.Delete(zip);

            ServicePointManager.SecurityProtocol = (SecurityProtocolType)3072;
            using (var wc = new WebClient())
            {
                wc.Headers.Add("User-Agent", "ASMR-Auto-Trimmer/" + AppVersion);
                wc.DownloadFile(RuntimeUrl, zip);
            }

            if (Directory.Exists(RuntimeRoot))
            {
                foreach (var file in Directory.GetFiles(RuntimeRoot))
                {
                    try { File.Delete(file); } catch { }
                }
            }
            ZipFile.ExtractToDirectory(zip, RuntimeRoot);
            File.Delete(zip);

            if (!File.Exists(setup) || !File.Exists(engine))
                    throw new Exception("Runtime 解压后缺少 setup.ps1 或 engine.py。");
                Append("[bootstrap] runtime 已解压。");
        }

        void RunSetup()
        {
            var ps = Path.Combine(RuntimeRoot, "setup.ps1");
            var rc = RunProcess(
                "powershell.exe",
                "-NoLogo -NoProfile -ExecutionPolicy Bypass -File \"" + ps + "\"",
                RuntimeRoot
            );
                if (rc != 0) throw new Exception("运行环境安装失败，退出码 " + rc + "，请查看日志。");
        }

        void RunEngine()
        {
            Directory.CreateDirectory(outputBox.Text.Trim());
            var py = Path.Combine(RuntimeRoot, ".venv", "Scripts", "python.exe");
            var engine = Path.Combine(RuntimeRoot, "engine.py");
            if (!File.Exists(py)) throw new Exception("Python runtime 不存在：" + py);

            var args = "\"" + engine + "\" --input \"" + inputBox.Text.Trim() + "\" --output \"" + outputBox.Text.Trim() + "\"";
            var rc = RunProcess(py, args, RuntimeRoot);
            if (rc != 0) throw new Exception("音频处理失败，退出码 " + rc + "，请查看日志。");
        }

        int RunProcess(string exe, string args, string cwd)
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
            p.OutputDataReceived += delegate(object sender, DataReceivedEventArgs e) { if (e.Data != null) Append(e.Data); };
            p.ErrorDataReceived += delegate(object sender, DataReceivedEventArgs e) { if (e.Data != null) Append(e.Data); };
            p.Start();
            p.BeginOutputReadLine();
            p.BeginErrorReadLine();
            p.WaitForExit();
            return p.ExitCode;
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
