using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;

[assembly: System.Reflection.AssemblyTitle("ASMR Auto Trimmer")]
[assembly: System.Reflection.AssemblyDescription("Preference-trained automatic ASMR ear-licking trimmer")]
[assembly: System.Reflection.AssemblyCompany("Su-long-ai")]
[assembly: System.Reflection.AssemblyProduct("ASMR Auto Trimmer")]
[assembly: System.Reflection.AssemblyVersion("0.7.1.0")]
[assembly: System.Reflection.AssemblyFileVersion("0.7.1.0")]

namespace ASMRAutoTrimmer
{
    sealed class InstallPausedException : Exception { }
    sealed class InstallCanceledException : Exception { }

    public class MainForm : Form
    {
        const string AppVersion = "0.7.1";
        const string LegacyRuntimeVersion = "0.7.0";
        const string RuntimeUrl = "https://github.com/Su-long-ai/asmr-auto-trimmer/releases/download/v0.7.1/runtime-v0.7.1.zip";
        const long ExpectedM2dWeightBytes = 1694677655L;

        readonly string RuntimeRoot;
        readonly TextBox inputBox = new TextBox();
        readonly TextBox outputBox = new TextBox();
        readonly TextBox logBox = new TextBox();
        readonly CheckBox gpuCheck = new CheckBox();
        readonly Button checkButton = new Button();
        readonly Button installButton = new Button();
        readonly Button pauseButton = new Button();
        readonly Button cancelButton = new Button();
        readonly Button runButton = new Button();
        readonly Button openButton = new Button();
        readonly Label status = new Label();

        readonly object processLock = new object();
        Process currentProcess;
        volatile bool installRunning;
        volatile bool pauseRequested;
        volatile bool cancelRequested;

        public MainForm()
        {
            var appBase = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "ASMR-Auto-Trimmer"
            );
            var legacy = Path.Combine(appBase, LegacyRuntimeVersion);
            var current = Path.Combine(appBase, AppVersion);
            RuntimeRoot = Directory.Exists(legacy) ? legacy : current;

            Text = "ASMR Auto Trimmer v" + AppVersion;
            Width = 850;
            Height = 630;
            StartPosition = FormStartPosition.CenterScreen;
            MinimumSize = new Size(800, 560);
            Font = new Font("Microsoft YaHei UI", 9F);

            var title = new Label();
            title.Text = "ASMR Auto Trimmer · v0.7.1 · Boundary Refiner";
            title.Font = new Font(Font.FontFamily, 15F, FontStyle.Bold);
            title.AutoSize = true;
            title.Left = 22;
            title.Top = 18;
            Controls.Add(title);

            var subtitle = new Label();
            subtitle.Text = "检查环境不联网；安装单独进行，并支持暂停 / 继续 / 取消。";
            subtitle.AutoSize = true;
            subtitle.Left = 24;
            subtitle.Top = 52;
            Controls.Add(subtitle);

            AddLabel("输入", 24, 92);
            inputBox.Left = 80; inputBox.Top = 88; inputBox.Width = 565;
            Controls.Add(inputBox);

            var fileBtn = new Button();
            fileBtn.Text = "选择音频";
            fileBtn.Left = 655; fileBtn.Top = 86; fileBtn.Width = 78;
            fileBtn.Click += delegate { PickFile(); };
            Controls.Add(fileBtn);

            var folderBtn = new Button();
            folderBtn.Text = "选择专辑";
            folderBtn.Left = 738; folderBtn.Top = 86; folderBtn.Width = 78;
            folderBtn.Click += delegate { PickAlbum(); };
            Controls.Add(folderBtn);

            AddLabel("输出", 24, 132);
            outputBox.Left = 80; outputBox.Top = 128; outputBox.Width = 653;
            Controls.Add(outputBox);

            var outBtn = new Button();
            outBtn.Text = "浏览";
            outBtn.Left = 738; outBtn.Top = 126; outBtn.Width = 78;
            outBtn.Click += delegate { PickOutput(); };
            Controls.Add(outBtn);

            gpuCheck.Text = "NVIDIA CUDA GPU";
            gpuCheck.Left = 80; gpuCheck.Top = 166; gpuCheck.AutoSize = true;
            gpuCheck.Enabled = false;
            Controls.Add(gpuCheck);

            checkButton.Text = "检查环境";
            checkButton.Left = 80; checkButton.Top = 202; checkButton.Width = 105; checkButton.Height = 34;
            checkButton.Click += delegate { CheckEnvironmentAsync(); };
            Controls.Add(checkButton);

            installButton.Text = "安装 / 更新环境";
            installButton.Left = 195; installButton.Top = 202; installButton.Width = 135; installButton.Height = 34;
            installButton.Click += delegate { StartInstall(); };
            Controls.Add(installButton);

            pauseButton.Text = "暂停安装";
            pauseButton.Left = 340; pauseButton.Top = 202; pauseButton.Width = 95; pauseButton.Height = 34;
            pauseButton.Enabled = false;
            pauseButton.Click += delegate { PauseInstall(); };
            Controls.Add(pauseButton);

            cancelButton.Text = "取消";
            cancelButton.Left = 445; cancelButton.Top = 202; cancelButton.Width = 70; cancelButton.Height = 34;
            cancelButton.Enabled = false;
            cancelButton.Click += delegate { CancelInstall(); };
            Controls.Add(cancelButton);

            runButton.Text = "开始处理";
            runButton.Left = 525; runButton.Top = 202; runButton.Width = 115; runButton.Height = 34;
            runButton.Font = new Font(Font.FontFamily, 10F, FontStyle.Bold);
            runButton.Click += delegate { StartProcessing(); };
            Controls.Add(runButton);

            openButton.Text = "打开输出";
            openButton.Left = 650; openButton.Top = 202; openButton.Width = 95; openButton.Height = 34;
            openButton.Click += delegate { OpenOutput(); };
            Controls.Add(openButton);

            status.Text = "状态：就绪";
            status.Left = 755; status.Top = 211; status.AutoSize = true;
            Controls.Add(status);

            logBox.Left = 24; logBox.Top = 254; logBox.Width = 792; logBox.Height = 325;
            logBox.Multiline = true;
            logBox.ScrollBars = ScrollBars.Both;
            logBox.ReadOnly = true;
            logBox.WordWrap = false;
            logBox.Font = new Font("Consolas", 9F);
            logBox.Anchor = AnchorStyles.Top | AnchorStyles.Bottom | AnchorStyles.Left | AnchorStyles.Right;
            Controls.Add(logBox);

            Append("Runtime: " + RuntimeRoot);
            Append("“检查环境”只读取本机状态，不会联网、不会下载、不会安装。");
            Append("首次安装体积较大；安装时可暂停，继续时复用已下载的 .part / uv / HuggingFace 缓存。");
            Append("处理均在本地完成，不上传源音频。");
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

        void SetStatus(string message)
        {
            if (InvokeRequired)
            {
                BeginInvoke(new Action<string>(SetStatus), message);
                return;
            }
            status.Text = "状态：" + message;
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
            installButton.Text = paused ? "继续安装" : "安装 / 更新环境";
            pauseButton.Enabled = running;
            cancelButton.Enabled = running;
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
                    bool gpu = CommandAvailable("nvidia-smi.exe") && RunQuick("nvidia-smi.exe", "-L") == 0;
                    SetGpu(gpu);
                    Append("[check] NVIDIA GPU/driver: " + (gpu ? "OK" : "未检测到"));

                    bool ffmpeg = CommandAvailable("ffmpeg.exe") && CommandAvailable("ffprobe.exe");
                    Append("[check] FFmpeg/ffprobe: " + (ffmpeg ? "OK" : "未安装"));

                    var versionFile = Path.Combine(RuntimeRoot, "VERSION");
                    string runtimeVersion = File.Exists(versionFile) ? File.ReadAllText(versionFile).Trim() : "";
                    bool runtimeFiles = File.Exists(Path.Combine(RuntimeRoot, "setup.ps1")) &&
                                        File.Exists(Path.Combine(RuntimeRoot, "engine.py"));
                    Append("[check] Runtime 文件: " + (runtimeFiles ? ("已安装 " + runtimeVersion) : "未安装"));

                    bool python = File.Exists(Path.Combine(RuntimeRoot, ".venv", "Scripts", "python.exe"));
                    Append("[check] Python venv: " + (python ? "OK" : "未安装"));

                    var weight = Path.Combine(RuntimeRoot, "models", "m2d_clap_2025",
                        "m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025", "checkpoint-30.pth");
                    bool m2d = File.Exists(weight) && new FileInfo(weight).Length == ExpectedM2dWeightBytes;
                    Append("[check] M2D-CLAP checkpoint: " + (m2d ? "OK" : "未安装 / 不完整"));

                    bool ready = IsEnvironmentReady();
                    Append("[check] 总状态: " + (ready ? "READY，可以直接开始处理。" : "NOT READY；需要点击“安装 / 更新环境”。"));
                    if (runtimeFiles && runtimeVersion != AppVersion)
                        Append("[check] 已有旧 runtime " + runtimeVersion + "，安装更新时会复用现有模型和缓存。");

                    SetStatus(ready ? "环境就绪" : "环境未安装完整");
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
        }

        bool IsEnvironmentReady()
        {
            var ready = Path.Combine(RuntimeRoot, ".ready-v" + AppVersion);
            var py = Path.Combine(RuntimeRoot, ".venv", "Scripts", "python.exe");
            var setup = Path.Combine(RuntimeRoot, "setup.ps1");
            var engine = Path.Combine(RuntimeRoot, "engine.py");
            return File.Exists(ready) && File.Exists(py) && File.Exists(setup) && File.Exists(engine);
        }

        void StartInstall()
        {
            if (installRunning) return;
            pauseRequested = false;
            cancelRequested = false;
            SetInstallUi(true, false);
            SetStatus("安装中...");
            Append("=== 开始 / 继续安装环境 ===");

            Task.Factory.StartNew(delegate
            {
                try
                {
                    EnsureRuntimeFiles();
                    CheckInterrupted();
                    RunSetup();
                    CheckInterrupted();
                    Append("[done] 运行环境已准备好。");
                    SetStatus("环境就绪");
                    SetInstallUi(false, false);
                }
                catch (InstallPausedException)
                {
                    Append("[paused] 安装已暂停。再次点击“继续安装”会复用已有下载和缓存。");
                    SetStatus("已暂停");
                    SetInstallUi(false, true);
                }
                catch (InstallCanceledException)
                {
                    Append("[canceled] 安装已取消；已下载缓存保留，之后可以继续。");
                    SetStatus("已取消");
                    SetInstallUi(false, false);
                }
                catch (Exception ex)
                {
                    Append("[error] " + ex.Message);
                    SetStatus("安装失败");
                    SetInstallUi(false, false);
                    BeginInvoke(new Action(delegate
                    {
                        MessageBox.Show(this, ex.Message, "ASMR Auto Trimmer - 安装错误", MessageBoxButtons.OK, MessageBoxIcon.Error);
                    }));
                }
            });
        }

        void PauseInstall()
        {
            if (!installRunning) return;
            pauseRequested = true;
            Append("[pause] 正在暂停当前安装步骤...");
            SetStatus("正在暂停...");
            KillCurrentProcessTree();
        }

        void CancelInstall()
        {
            if (!installRunning) return;
            cancelRequested = true;
            Append("[cancel] 正在取消当前安装...");
            SetStatus("正在取消...");
            KillCurrentProcessTree();
        }

        void StartProcessing()
        {
            if (installRunning) return;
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
            if (!IsEnvironmentReady())
            {
                MessageBox.Show(this, "运行环境尚未安装完整。\n\n“检查环境”不会下载；请点击“安装 / 更新环境”完成安装。", "ASMR Auto Trimmer");
                return;
            }

            checkButton.Enabled = false;
            installButton.Enabled = false;
            runButton.Enabled = false;
            SetStatus("处理中...");
            Task.Factory.StartNew(delegate
            {
                try
                {
                    RunEngine();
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
                    BeginInvoke(new Action(delegate
                    {
                        checkButton.Enabled = true;
                        installButton.Enabled = true;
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
            var versionFile = Path.Combine(RuntimeRoot, "VERSION");
            var setup = Path.Combine(RuntimeRoot, "setup.ps1");
            var engine = Path.Combine(RuntimeRoot, "engine.py");
            var installedVersion = File.Exists(versionFile) ? File.ReadAllText(versionFile).Trim() : "";
            if (File.Exists(setup) && File.Exists(engine) && installedVersion == AppVersion) return;

            Append("[bootstrap] 获取 runtime-v" + AppVersion + ".zip（支持断点续传）...");
            Directory.CreateDirectory(RuntimeRoot);
            var zip = Path.Combine(Path.GetTempPath(), "asmr-auto-trimmer-runtime-" + AppVersion + ".zip");
            DownloadFileResumable(RuntimeUrl, zip);
            CheckInterrupted();

            // Preserve installed .venv/models/vendor caches, replace only files shipped by runtime ZIP.
            using (var archive = ZipFile.OpenRead(zip))
            {
                foreach (var entry in archive.Entries)
                {
                    if (String.IsNullOrEmpty(entry.Name)) continue;
                    var target = Path.Combine(RuntimeRoot, entry.FullName.Replace('/', Path.DirectorySeparatorChar));
                    var parent = Path.GetDirectoryName(target);
                    if (!Directory.Exists(parent)) Directory.CreateDirectory(parent);
                    entry.ExtractToFile(target, true);
                }
            }
            File.Delete(zip);

            if (!File.Exists(setup) || !File.Exists(engine))
                throw new Exception("Runtime 解压后缺少 setup.ps1 或 engine.py。");
            Append("[bootstrap] runtime 已更新到 v" + AppVersion + "。");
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
                        Append("[download] 服务器未接受断点，重新开始该文件。");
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
                                    SetStatus("下载 " + pct + "%");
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

        void RunSetup()
        {
            var ps = Path.Combine(RuntimeRoot, "setup.ps1");
            var rc = RunProcess(
                "powershell.exe",
                "-NoLogo -NoProfile -ExecutionPolicy Bypass -File \"" + ps + "\"",
                RuntimeRoot,
                true
            );
            CheckInterrupted();
            if (rc != 0) throw new Exception("运行环境安装失败，退出码 " + rc + "，请查看日志。");
        }

        void RunEngine()
        {
            Directory.CreateDirectory(outputBox.Text.Trim());
            var py = Path.Combine(RuntimeRoot, ".venv", "Scripts", "python.exe");
            var engine = Path.Combine(RuntimeRoot, "engine.py");
            if (!File.Exists(py)) throw new Exception("Python runtime 不存在：" + py);

            var args = "\"" + engine + "\" --input \"" + inputBox.Text.Trim() + "\" --output \"" + outputBox.Text.Trim() + "\"";
            var rc = RunProcess(py, args, RuntimeRoot, false);
            if (rc != 0) throw new Exception("音频处理失败，退出码 " + rc + "，请查看日志。");
        }

        int RunProcess(string exe, string args, string cwd, bool installationProcess)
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
                Append("[pause] 停止当前安装进程时出现提示：" + ex.Message);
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

        int RunQuick(string exe, string args)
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
                if (!p.WaitForExit(5000))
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
