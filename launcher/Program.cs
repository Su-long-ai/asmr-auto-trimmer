using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Security.Cryptography;
using System.Text;
using System.Reflection;
using System.Threading.Tasks;
using System.Windows.Forms;

[assembly: System.Reflection.AssemblyTitle("ASMR Auto Trimmer")]
[assembly: System.Reflection.AssemblyDescription("Preference-trained automatic ASMR ear-licking trimmer")]
[assembly: System.Reflection.AssemblyCompany("Su-long-ai")]
[assembly: System.Reflection.AssemblyProduct("ASMR Auto Trimmer")]
[assembly: System.Reflection.AssemblyInformationalVersion("0.7.6")]
[assembly: System.Reflection.AssemblyVersion("0.7.6.0")]
[assembly: System.Reflection.AssemblyFileVersion("0.7.6.0")]

namespace ASMRAutoTrimmer
{
    sealed class InstallPausedException : Exception { }
    sealed class InstallCanceledException : Exception { }

    sealed class ReuseProfile
    {
        public string Python = "";
        public string ModelRoot = "";
        public string M2dRepo = "";
        public string M2dCheckpoint = "";
        public string AudioSetFitSrc = "";
        public string M2dTorchScript = "";
        public string AtstRepo = "";
        public string AtstCheckpoint = "";
        public string Source = "";

        public Dictionary<string, string> EnvironmentMap()
        {
            var d = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            d["ASMR_PYTHON"] = Python;
            d["ASMR_V9_PYTHON"] = Python;
            d["ASMR_MODEL_ROOT"] = ModelRoot;
            d["ASMR_M2D_REPO"] = M2dRepo;
            d["ASMR_M2D_CHECKPOINT"] = M2dCheckpoint;
            d["ASMR_AUDIOSETFIT_SRC"] = AudioSetFitSrc;
            if (File.Exists(M2dTorchScript)) d["ASMR_M2D_TORCHSCRIPT"] = M2dTorchScript;
            if (Directory.Exists(AtstRepo)) d["ASMR_ATST_REPO"] = AtstRepo;
            if (File.Exists(AtstCheckpoint)) d["ASMR_ATST_CHECKPOINT"] = AtstCheckpoint;
            d["PYTHONDONTWRITEBYTECODE"] = "1";
            d["HF_DATASETS_OFFLINE"] = "1";
            d["HF_HUB_OFFLINE"] = "1";
            d["TRANSFORMERS_OFFLINE"] = "1";
            d["HF_HUB_DISABLE_PROGRESS_BARS"] = "1";
            d["TOKENIZERS_PARALLELISM"] = "false";
            return d;
        }
    }

    public class MainForm : Form
    {
        const string AppVersion = "0.7.6";
        const string LegacyRuntimeVersion = "0.7.0";
        const string RuntimeUrl = "https://github.com/Su-long-ai/asmr-auto-trimmer/releases/download/v0.7.6/runtime-v0.7.6.zip";
        const long ExpectedM2dWeightBytes = 1694677655L;

        readonly string AppBase;
        readonly string RuntimeRoot;
        readonly string ReuseProfilePath;

        readonly TextBox inputBox = new TextBox();
        readonly TextBox outputBox = new TextBox();
        readonly TextBox logBox = new TextBox();
        readonly ComboBox outputModeBox = new ComboBox();
        readonly ComboBox processingModeBox = new ComboBox();
        readonly ComboBox outputFormatBox = new ComboBox();
        readonly CheckBox gpuCheck = new CheckBox();
        readonly CheckBox nextgenPreciseCheck = new CheckBox();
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
            AppBase = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "ASMR-Auto-Trimmer"
            );
            ReuseProfilePath = Path.Combine(AppBase, "reuse-profile.env");

            var legacy = Path.Combine(AppBase, LegacyRuntimeVersion);
            var current = Path.Combine(AppBase, AppVersion);
            RuntimeRoot = Directory.Exists(legacy) ? legacy : current;

            Text = "ASMR Auto Trimmer v" + AppVersion;
            Width = 880;
            Height = 690;
            StartPosition = FormStartPosition.CenterScreen;
            MinimumSize = new Size(820, 620);
            Font = new Font("Microsoft YaHei UI", 9F);

            var title = new Label();
            title.Text = "ASMR Auto Trimmer · v0.7.6 · NextGen Precise";
            title.Font = new Font(Font.FontFamily, 15F, FontStyle.Bold);
            title.AutoSize = true;
            title.Left = 22;
            title.Top = 18;
            Controls.Add(title);

            var subtitle = new Label();
            subtitle.Text = "优先复用本机已验证环境；检查不联网，只有缺失项才下载。";
            subtitle.AutoSize = true;
            subtitle.Left = 24;
            subtitle.Top = 52;
            Controls.Add(subtitle);

            AddLabel("输入", 24, 92);
            inputBox.Left = 80; inputBox.Top = 88; inputBox.Width = 595;
            Controls.Add(inputBox);

            var fileBtn = new Button();
            fileBtn.Text = "选择音频";
            fileBtn.Left = 685; fileBtn.Top = 86; fileBtn.Width = 78;
            fileBtn.Click += delegate { PickFile(); };
            Controls.Add(fileBtn);

            var folderBtn = new Button();
            folderBtn.Text = "选择专辑";
            folderBtn.Left = 768; folderBtn.Top = 86; folderBtn.Width = 78;
            folderBtn.Click += delegate { PickAlbum(); };
            Controls.Add(folderBtn);

            AddLabel("输出", 24, 132);
            outputBox.Left = 80; outputBox.Top = 128; outputBox.Width = 683;
            Controls.Add(outputBox);

            var outBtn = new Button();
            outBtn.Text = "浏览";
            outBtn.Left = 768; outBtn.Top = 126; outBtn.Width = 78;
            outBtn.Click += delegate { PickOutput(); };
            Controls.Add(outBtn);

            AddLabel("输出方式", 24, 171);
            outputModeBox.Left = 80; outputModeBox.Top = 166; outputModeBox.Width = 290;
            outputModeBox.DropDownStyle = ComboBoxStyle.DropDownList;
            outputModeBox.Items.Add("单轨（默认）");
            outputModeBox.Items.Add("合并专辑 FLAC");
            outputModeBox.Items.Add("单轨 + 合并专辑");
            outputModeBox.SelectedIndex = 0;
            Controls.Add(outputModeBox);

            gpuCheck.Text = "NVIDIA CUDA GPU";
            gpuCheck.Left = 390; gpuCheck.Top = 169; gpuCheck.AutoSize = true;
            gpuCheck.Enabled = false;
            Controls.Add(gpuCheck);

            AddLabel("处理模式", 24, 207);
            processingModeBox.Left = 80; processingModeBox.Top = 202; processingModeBox.Width = 290;
            processingModeBox.DropDownStyle = ComboBoxStyle.DropDownList;
            processingModeBox.Items.Add("NextGen 连续好段（推荐）");
            processingModeBox.Items.Add("Standard 旧流水线");
            processingModeBox.Items.Add("Aggressive 旧激进");
            processingModeBox.SelectedIndex = 0;
            Controls.Add(processingModeBox);

            AddLabel("NextGen 格式", 390, 207);
            outputFormatBox.Left = 480; outputFormatBox.Top = 202; outputFormatBox.Width = 105;
            outputFormatBox.DropDownStyle = ComboBoxStyle.DropDownList;
            outputFormatBox.Items.Add("FLAC");
            outputFormatBox.Items.Add("WAV");
            outputFormatBox.Items.Add("M4A");
            outputFormatBox.Items.Add("MP3");
            outputFormatBox.SelectedIndex = 0;
            Controls.Add(outputFormatBox);

            nextgenPreciseCheck.Text = "精确增强（可选）";
            nextgenPreciseCheck.Left = 605;
            nextgenPreciseCheck.Top = 205;
            nextgenPreciseCheck.AutoSize = true;
            nextgenPreciseCheck.Checked = false;
            Controls.Add(nextgenPreciseCheck);
            processingModeBox.SelectedIndexChanged += delegate { RefreshPreciseAvailability(); };
            RefreshPreciseAvailability();

            checkButton.Text = "检查环境";
            checkButton.Left = 80; checkButton.Top = 238; checkButton.Width = 105; checkButton.Height = 34;
            checkButton.Click += delegate { CheckEnvironmentAsync(); };
            Controls.Add(checkButton);

            installButton.Text = "安装 / 接入环境";
            installButton.Left = 195; installButton.Top = 238; installButton.Width = 135; installButton.Height = 34;
            installButton.Click += delegate { StartInstall(); };
            Controls.Add(installButton);

            pauseButton.Text = "暂停安装";
            pauseButton.Left = 340; pauseButton.Top = 238; pauseButton.Width = 95; pauseButton.Height = 34;
            pauseButton.Enabled = false;
            pauseButton.Click += delegate { PauseInstall(); };
            Controls.Add(pauseButton);

            cancelButton.Text = "取消";
            cancelButton.Left = 445; cancelButton.Top = 238; cancelButton.Width = 70; cancelButton.Height = 34;
            cancelButton.Enabled = false;
            cancelButton.Click += delegate { CancelInstall(); };
            Controls.Add(cancelButton);

            runButton.Text = "开始处理";
            runButton.Left = 525; runButton.Top = 238; runButton.Width = 115; runButton.Height = 34;
            runButton.Font = new Font(Font.FontFamily, 10F, FontStyle.Bold);
            runButton.Click += delegate { StartProcessing(); };
            Controls.Add(runButton);

            openButton.Text = "打开输出";
            openButton.Left = 650; openButton.Top = 238; openButton.Width = 95; openButton.Height = 34;
            openButton.Click += delegate { OpenOutput(); };
            Controls.Add(openButton);

            status.Text = "状态：就绪";
            status.Left = 755; status.Top = 247; status.AutoSize = true;
            Controls.Add(status);

            logBox.Left = 24; logBox.Top = 290; logBox.Width = 822; logBox.Height = 345;
            logBox.Multiline = true;
            logBox.ScrollBars = ScrollBars.Both;
            logBox.ReadOnly = true;
            logBox.WordWrap = false;
            logBox.Font = new Font("Consolas", 9F);
            logBox.Anchor = AnchorStyles.Top | AnchorStyles.Bottom | AnchorStyles.Left | AnchorStyles.Right;
            Controls.Add(logBox);

            Append("Runtime: " + RuntimeRoot);
            Append("复用配置: " + ReuseProfilePath);
            Append("“检查环境”只读取本机状态，不联网、不下载、不安装。");
            Append("若已有兼容 Python/模型，会优先复用；只有确实缺失时才进入下载。");
            Append("处理模式默认 NextGen：主动寻找连续好段；Standard / Aggressive 保留作回退。");
            Append("NextGen 单轨格式可选：FLAC / WAV / M4A / MP3；合并专辑仍输出 FLAC。");
            Append("处理均在本地完成，不上传源音频。");
        }

        void RefreshPreciseAvailability()
        {
            bool available = processingModeBox.SelectedIndex == 0;
            if (!available) nextgenPreciseCheck.Checked = false;
            nextgenPreciseCheck.Enabled = available;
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
            installButton.Text = paused ? "继续安装" : "安装 / 接入环境";
            pauseButton.Enabled = running;
            cancelButton.Enabled = running;
        }

        Dictionary<string, string> ReadProfileValues()
        {
            var d = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            if (File.Exists(ReuseProfilePath))
            {
                foreach (var raw in File.ReadAllLines(ReuseProfilePath))
                {
                    var line = raw.Trim();
                    if (line.Length == 0 || line.StartsWith("#")) continue;
                    var i = line.IndexOf('=');
                    if (i <= 0) continue;
                    var key = line.Substring(0, i).Trim();
                    var val = line.Substring(i + 1).Trim().Trim('"');
                    if (key.Length > 0 && val.Length > 0) d[key] = val;
                }
            }

            string[] keys = new string[] {
                "ASMR_PYTHON", "ASMR_MODEL_ROOT", "ASMR_M2D_REPO",
                "ASMR_M2D_CHECKPOINT", "ASMR_AUDIOSETFIT_SRC", "ASMR_M2D_TORCHSCRIPT", "ASMR_ATST_REPO", "ASMR_ATST_CHECKPOINT"
            };
            foreach (var key in keys)
            {
                var val = Environment.GetEnvironmentVariable(key);
                if (!String.IsNullOrWhiteSpace(val)) d[key] = val.Trim();
            }
            return d;
        }

        bool HasFile(string root, string rel)
        {
            try { return File.Exists(Path.Combine(root, rel)); }
            catch { return false; }
        }

        ReuseProfile LoadReusableProfile(bool validatePython, bool emitLog)
        {
            var d = ReadProfileValues();
            string py, modelRoot, m2dRepo, m2dCheckpoint, audioSetFit;
            if (!d.TryGetValue("ASMR_PYTHON", out py) ||
                !d.TryGetValue("ASMR_MODEL_ROOT", out modelRoot) ||
                !d.TryGetValue("ASMR_M2D_REPO", out m2dRepo) ||
                !d.TryGetValue("ASMR_AUDIOSETFIT_SRC", out audioSetFit))
                return null;

            if (!d.TryGetValue("ASMR_M2D_CHECKPOINT", out m2dCheckpoint))
            {
                m2dCheckpoint = Path.Combine(
                    modelRoot, "m2d_clap_2025",
                    "m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025",
                    "checkpoint-30.pth"
                );
            }

            var p = new ReuseProfile();
            p.Python = py;
            p.ModelRoot = modelRoot;
            p.M2dRepo = m2dRepo;
            p.M2dCheckpoint = m2dCheckpoint;
            p.AudioSetFitSrc = audioSetFit;
            d.TryGetValue("ASMR_M2D_TORCHSCRIPT", out p.M2dTorchScript);
            d.TryGetValue("ASMR_ATST_REPO", out p.AtstRepo);
            d.TryGetValue("ASMR_ATST_CHECKPOINT", out p.AtstCheckpoint);
            p.Source = File.Exists(ReuseProfilePath) ? ReuseProfilePath : "process environment";

            if (!File.Exists(p.Python)) return null;
            if (!Directory.Exists(p.ModelRoot)) return null;
            if (!Directory.Exists(p.M2dRepo)) return null;
            if (!Directory.Exists(p.AudioSetFitSrc)) return null;
            if (!File.Exists(Path.Combine(p.M2dRepo, "examples", "portable_m2d.py"))) return null;
            if (!Directory.Exists(Path.Combine(p.AudioSetFitSrc, "audiosetfit"))) return null;
            var m2dMarker = Path.Combine(p.M2dRepo, ".asmr_source_revision");
            var asfMarker = Path.Combine(Directory.GetParent(p.AudioSetFitSrc).FullName, ".asmr_source_revision");
            if (!File.Exists(m2dMarker) ||
                File.ReadAllText(m2dMarker).Trim() != "3d0c4de9447c404a8d3f9f37e04f53bc902e09b3") return null;
            if (!File.Exists(asfMarker) ||
                File.ReadAllText(asfMarker).Trim() != "85dd7e5ab2f4e912cd5a3dec8e4a510b3cf8a1f3") return null;
            if (!File.Exists(p.M2dCheckpoint)) return null;
            if (new FileInfo(p.M2dCheckpoint).Length != ExpectedM2dWeightBytes) return null;

            string[,] required = new string[,] {
                {"faster_whisper_base", "config.json"},
                {"faster_whisper_base", "model.bin"},
                {"faster_whisper_base", "tokenizer.json"},
                {"faster_whisper_base", "vocabulary.txt"},
                {"faster_whisper_small", "config.json"},
                {"faster_whisper_small", "model.bin"},
                {"faster_whisper_small", "tokenizer.json"},
                {"faster_whisper_small", "vocabulary.txt"},
                {"voiceclap_commercial", "config.json"},
                {"voiceclap_commercial", "model.safetensors"},
                {"vocal_burst_detector_v2", "vocal_burst_mlp_v2.pt"},
                {"clap_htsat_unfused", "config.json"},
                {"clap_htsat_unfused", "pytorch_model.bin"},
                {"clap_htsat_unfused", "preprocessor_config.json"}
            };
            for (int i = 0; i < required.GetLength(0); i++)
            {
                if (!HasFile(p.ModelRoot, Path.Combine(required[i,0], required[i,1]))) return null;
            }

            if (validatePython)
            {
                var code =
                    "import torch,torchvision,sklearn,joblib;" +
                    "assert torch.__version__=='2.13.0+cu126',torch.__version__;" +
                    "assert torchvision.__version__=='0.28.0+cu126',torchvision.__version__;" +
                    "assert sklearn.__version__=='1.9.0',sklearn.__version__;" +
                    "assert joblib.__version__=='1.5.3',joblib.__version__;" +
                    "assert torch.cuda.is_available()";
                var rc = RunQuick(p.Python, "-c \"" + code + "\"", 15000);
                if (rc != 0) return null;
            }

            if (emitLog)
            {
                Append("[reuse] 已验证兼容现有环境。");
                Append("[reuse] Python: " + p.Python);
                Append("[reuse] Models: " + p.ModelRoot);
                Append("[reuse] M2D: " + p.M2dRepo);
                Append("[reuse] AudioSetFit: " + p.AudioSetFitSrc);
            }
            return p;
        }

        void ApplyProfileEnvironment(ProcessStartInfo psi, ReuseProfile profile)
        {
            if (profile == null) return;
            foreach (var kv in profile.EnvironmentMap())
                psi.EnvironmentVariables[kv.Key] = kv.Value;
        }

        static string HashBytes(byte[] data)
        {
            using (var sha = SHA256.Create())
                return BitConverter.ToString(sha.ComputeHash(data)).Replace("-", "").ToLowerInvariant();
        }

        static string HashFile(string path)
        {
            using (var sha = SHA256.Create())
            using (var stream = File.OpenRead(path))
                return BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", "").ToLowerInvariant();
        }

        // The build embeds this exact manifest in the launcher EXE. A copied
        // VERSION or a sparse old runtime with matching filenames is insufficient.
        internal static bool RuntimePayloadMatches(string root)
        {
            try
            {
                if (!Directory.Exists(root)) return false;
                var ver = Path.Combine(root, "VERSION");
                var index = Path.Combine(root, "runtime.identity.tsv");
                if (!File.Exists(ver) || File.ReadAllText(ver).Trim() != AppVersion ||
                    !File.Exists(index)) return false;
                byte[] expected;
                using (var res = Assembly.GetExecutingAssembly().GetManifestResourceStream("ASMRRuntimeIdentity"))
                {
                    if (res == null) return false;
                    using (var m = new MemoryStream()) { res.CopyTo(m); expected = m.ToArray(); }
                }
                if (HashBytes(expected) != HashFile(index)) return false;
                string[] lines = new UTF8Encoding(false, true).GetString(expected).Split(new char[] {'\n'}, StringSplitOptions.RemoveEmptyEntries);
                if (lines.Length < 2 || lines[0].TrimEnd('\r') != "VERSION\t" + AppVersion) return false;
                string fullRoot = Path.GetFullPath(root).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar) + Path.DirectorySeparatorChar;
                var paths = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                for (int i = 1; i < lines.Length; i++)
                {
                    var parts = lines[i].TrimEnd('\r').Split('\t');
                    if (parts.Length != 2 || parts[0].Length != 64) return false;
                    string relative = parts[1];
                    if (relative.Length == 0 || Path.IsPathRooted(relative) || relative.Contains(":") ||
                        relative.Contains("\\") || Array.Exists(relative.Split('/'), x => x.Length == 0 || x == "." || x == "..")) return false;
                    if (!paths.Add(relative)) return false;
                    var target = Path.GetFullPath(Path.Combine(fullRoot, relative.Replace('/', Path.DirectorySeparatorChar)));
                    if (!target.StartsWith(fullRoot, StringComparison.OrdinalIgnoreCase) ||
                        !File.Exists(target) || HashFile(target) != parts[0]) return false;
                }
                return paths.Contains("VERSION") && paths.Contains("engine.py") &&
                    paths.Contains("asmr_batch_trim.py") && paths.Contains("nextgen_selector.py") &&
                    paths.Contains("nextgen_atst_shadow.py") && paths.Contains("verify_install.py");
            }
            catch { return false; }
        }

        bool RuntimeFilesCurrent() { return RuntimePayloadMatches(RuntimeRoot); }

        internal static void ApplyVerifiedRuntimeArchive(string zipPath, string root)
        {
            byte[] raw;
            using (var embedded = Assembly.GetExecutingAssembly().GetManifestResourceStream("ASMRRuntimeIdentity"))
            {
                if (embedded == null) throw new InvalidDataException("Missing embedded runtime identity.");
                using (var mem = new MemoryStream()) { embedded.CopyTo(mem); raw = mem.ToArray(); }
            }
            string[] lines = new UTF8Encoding(false, true).GetString(raw).Split(new char[] {'\n'}, StringSplitOptions.RemoveEmptyEntries);
            if (lines.Length < 2 || lines[0].TrimEnd('\r') != "VERSION\t" + AppVersion) throw new InvalidDataException("Invalid embedded version.");
            var expected = new Dictionary<string,string>(StringComparer.OrdinalIgnoreCase);
            for (int i = 1; i < lines.Length; i++)
            {
                string[] part = lines[i].TrimEnd('\r').Split('\t');
                if (part.Length != 2 || part[0].Length != 64 || !ArchiveMemberSafe(part[1])) throw new InvalidDataException("Invalid embedded member.");
                expected.Add(part[1], part[0]);
            }
            expected.Add("runtime.identity.tsv", HashBytes(raw));
            string fullRoot = Path.GetFullPath(root).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar) + Path.DirectorySeparatorChar;
            using (var archive = ZipFile.OpenRead(zipPath))
            {
                var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                foreach (var entry in archive.Entries)
                {
                    // Our release contains only exact file entries and no unlisted material.
                    string wanted;
                    if (!ArchiveMemberSafe(entry.FullName) || !expected.TryGetValue(entry.FullName, out wanted) || !seen.Add(entry.FullName))
                        throw new InvalidDataException("Unknown or duplicate runtime archive member.");
                    string observed;
                    using (var sha = SHA256.Create())
                    using (var stream = entry.Open()) observed = BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", "").ToLowerInvariant();
                    if (observed != wanted) throw new InvalidDataException("Runtime archive member hash mismatch: " + entry.FullName);
                }
                if (seen.Count != expected.Count) throw new InvalidDataException("Runtime archive is incomplete.");
                // Only verified paths and bytes are copied, preserving installed venv, model caches and local configuration.
                Directory.CreateDirectory(root);
                foreach (var entry in archive.Entries)
                {
                    var target = Path.GetFullPath(Path.Combine(fullRoot, entry.FullName.Replace('/', Path.DirectorySeparatorChar)));
                    if (!target.StartsWith(fullRoot, StringComparison.OrdinalIgnoreCase)) throw new InvalidDataException("Unsafe runtime destination.");
                    Directory.CreateDirectory(Path.GetDirectoryName(target));
                    entry.ExtractToFile(target, true);
                }
            }
            if (!RuntimePayloadMatches(root)) throw new InvalidDataException("Installed runtime identity does not match launcher.");
        }

        static bool ArchiveMemberSafe(string name)
        {
            return !String.IsNullOrEmpty(name) && !Path.IsPathRooted(name) && !name.Contains(":") && !name.Contains("\\") &&
                !Array.Exists(name.Split('/'), x => x.Length == 0 || x == "." || x == "..");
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
                    bool gpu = CommandAvailable("nvidia-smi.exe") && RunQuick("nvidia-smi.exe", "-L", 5000) == 0;
                    SetGpu(gpu);
                    Append("[check] NVIDIA GPU/driver: " + (gpu ? "OK" : "未检测到"));

                    bool ffmpeg = CommandAvailable("ffmpeg.exe") && CommandAvailable("ffprobe.exe");
                    Append("[check] FFmpeg/ffprobe: " + (ffmpeg ? "OK" : "未安装"));

                    var versionFile = Path.Combine(RuntimeRoot, "VERSION");
                    string runtimeVersion = File.Exists(versionFile) ? File.ReadAllText(versionFile).Trim() : "";
                    bool runtimeCurrent = RuntimeFilesCurrent();
                    Append("[check] 产品 Runtime: " + (runtimeCurrent ? ("OK v" + AppVersion) :
                        (runtimeVersion.Length > 0 ? ("已有 v" + runtimeVersion + "，需要更新小型 adapter") : "未安装")));

                    bool localPython = File.Exists(Path.Combine(RuntimeRoot, ".venv", "Scripts", "python.exe"));
                    Append("[check] 产品托管 Python: " + (localPython ? "存在" : "不存在"));

                    var localWeight = Path.Combine(RuntimeRoot, "models", "m2d_clap_2025",
                        "m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025", "checkpoint-30.pth");
                    bool localM2d = File.Exists(localWeight) && new FileInfo(localWeight).Length == ExpectedM2dWeightBytes;
                    Append("[check] 产品托管 M2D checkpoint: " + (localM2d ? "OK" : "未完成"));

                    var reuse = LoadReusableProfile(true, true);
                    if (reuse != null)
                    {
                        Append("[check] 可复用现有环境: READY。不会重复下载 Python / PyTorch / 大模型。");
                        if (runtimeCurrent)
                            Append("[check] 总状态: READY；现有环境可以直接接入。");
                        else
                            Append("[check] 总状态: 现有环境完整；只需更新约 4 MB runtime adapter。");
                        SetStatus(runtimeCurrent ? "已有环境可直接复用" : "已有环境完整，仅需小更新");
                    }
                    else
                    {
                        bool ready = IsEnvironmentReady();
                        Append("[check] 可复用现有环境: 未发现完整兼容配置。");
                        Append("[check] 总状态: " + (ready ? "READY" : "NOT READY；需要安装缺失项。"));
                        SetStatus(ready ? "环境就绪" : "存在缺失项");
                    }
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
            if (!RuntimeFilesCurrent() || !File.Exists(ready)) return false;
            var marker = File.ReadAllText(ready).Trim();
            if (marker.StartsWith("ready external", StringComparison.OrdinalIgnoreCase))
                return LoadReusableProfile(false, false) != null;
            var localPy = Path.Combine(RuntimeRoot, ".venv", "Scripts", "python.exe");
            return File.Exists(localPy);
        }

        void StartInstall()
        {
            if (installRunning) return;
            pauseRequested = false;
            cancelRequested = false;
            SetInstallUi(true, false);
            SetStatus("准备环境...");
            Append("=== 开始 / 继续环境接入 ===");

            Task.Factory.StartNew(delegate
            {
                try
                {
                    EnsureRuntimeFiles();
                    CheckInterrupted();

                    var reuse = LoadReusableProfile(true, true);
                    if (reuse != null)
                    {
                        Append("[reuse] 复用环境通过预检；跳过 Python / PyTorch / 模型下载。");
                        SetStatus("验证现有环境...");
                        RunVerifyWithProfile(reuse);
                    }
                    else
                    {
                        Append("[setup] 未发现完整兼容复用环境，进入缺失项安装。");
                        SetStatus("安装缺失项...");
                        RunSetup();
                    }

                    CheckInterrupted();
                    Append("[done] 运行环境已准备好。");
                    SetStatus("环境就绪");
                    SetInstallUi(false, false);
                }
                catch (InstallPausedException)
                {
                    Append("[paused] 环境准备已暂停；缓存与已下载内容保留。");
                    SetStatus("已暂停");
                    SetInstallUi(false, true);
                }
                catch (InstallCanceledException)
                {
                    Append("[canceled] 环境准备已取消；缓存保留，之后可以继续。");
                    SetStatus("已取消");
                    SetInstallUi(false, false);
                }
                catch (Exception ex)
                {
                    Append("[error] " + ex.Message);
                    SetStatus("环境准备失败");
                    SetInstallUi(false, false);
                    BeginInvoke(new Action(delegate
                    {
                        MessageBox.Show(this, ex.Message, "ASMR Auto Trimmer - 环境错误", MessageBoxButtons.OK, MessageBoxIcon.Error);
                    }));
                }
            });
        }

        void RunVerifyWithProfile(ReuseProfile reuse)
        {
            var verify = Path.Combine(RuntimeRoot, "verify_install.py");
            var rc = RunProcess(
                reuse.Python,
                "\"" + verify + "\"",
                RuntimeRoot,
                true,
                reuse
            );
            CheckInterrupted();
            if (rc != 0) throw new Exception("现有环境完整性验证失败，退出码 " + rc + "。");

            var ready = Path.Combine(RuntimeRoot, ".ready-v" + AppVersion);
            File.WriteAllText(ready, "ready external " + DateTime.Now.ToString("o") + Environment.NewLine);
            File.WriteAllText(Path.Combine(RuntimeRoot, ".active-reuse-profile"),
                ReuseProfilePath + Environment.NewLine);
            Append("[reuse] VERIFY_OK；已接入现有环境。");
        }

        void PauseInstall()
        {
            if (!installRunning) return;
            pauseRequested = true;
            Append("[pause] 正在暂停当前环境步骤...");
            SetStatus("正在暂停...");
            KillCurrentProcessTree();
        }

        void CancelInstall()
        {
            if (!installRunning) return;
            cancelRequested = true;
            Append("[cancel] 正在取消当前环境步骤...");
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
                var reuse = LoadReusableProfile(true, false);
                var msg = reuse != null
                    ? "已发现完整兼容的现有环境，但 v0.7.6 runtime 尚未接入。\n\n请点击“安装 / 接入环境”。这只会更新小型 runtime adapter，不会重复下载大模型。"
                    : "运行环境尚未准备完整。\n\n“检查环境”不会下载；请点击“安装 / 接入环境”完成缺失项。";
                MessageBox.Show(this, msg, "ASMR Auto Trimmer");
                return;
            }

            string mode, format, outputLayout;
            string args = CaptureEngineArguments(out mode, out format, out outputLayout);
            string output = outputBox.Text.Trim();

            checkButton.Enabled = false;
            installButton.Enabled = false;
            runButton.Enabled = false;
            SetStatus("处理中...");
            Task.Factory.StartNew(delegate
            {
                try
                {
                    RunEngine(args, output, mode, format, outputLayout);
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
            if (RuntimeFilesCurrent()) return;

            Append("[bootstrap] 更新 runtime-v" + AppVersion + ".zip（约 4 MB，可断点续传）...");
            Directory.CreateDirectory(RuntimeRoot);
            var zip = Path.Combine(Path.GetTempPath(), "asmr-auto-trimmer-runtime-" + AppVersion + ".zip");
            DownloadFileResumable(RuntimeUrl, zip);
            CheckInterrupted();

            ApplyVerifiedRuntimeArchive(zip, RuntimeRoot);
            File.Delete(zip);

            if (!RuntimeFilesCurrent())
                throw new Exception("Runtime 更新后版本或关键文件不正确。");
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
                        Append("[download] 服务器未接受断点，重新开始该小文件。");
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
                                    SetStatus("下载 runtime " + pct + "%");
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
                true,
                null
            );
            CheckInterrupted();
            if (rc != 0) throw new Exception("运行环境安装失败，退出码 " + rc + "，请查看日志。");
        }

        string CaptureEngineArguments(out string mode, out string format, out string outputLayout)
        {
            var engine = Path.Combine(RuntimeRoot, "engine.py");
            outputLayout = "tracks";
            if (outputModeBox.SelectedIndex == 1) outputLayout = "album";
            else if (outputModeBox.SelectedIndex == 2) outputLayout = "both";

            mode = "nextgen";
            if (processingModeBox.SelectedIndex == 1) mode = "standard";
            else if (processingModeBox.SelectedIndex == 2) mode = "aggressive";

            format = "flac";
            if (outputFormatBox.SelectedIndex == 1) format = "wav";
            else if (outputFormatBox.SelectedIndex == 2) format = "m4a";
            else if (outputFormatBox.SelectedIndex == 3) format = "mp3";

            string args = "\"" + engine + "\" --input \"" + inputBox.Text.Trim() +
                "\" --output \"" + outputBox.Text.Trim() +
                "\" --mode " + mode + " --format " + format +
                " --output-layout " + outputLayout;
            if (mode == "nextgen" && nextgenPreciseCheck.Checked) args += " --nextgen-precise";
            return args;
        }

        void RunEngine(string args, string output, string mode, string format, string outputLayout)
        {
            Directory.CreateDirectory(output);
            var reuse = LoadReusableProfile(false, false);
            string py;
            if (reuse != null)
                py = reuse.Python;
            else
                py = Path.Combine(RuntimeRoot, ".venv", "Scripts", "python.exe");

            if (!File.Exists(py)) throw new Exception("Python runtime 不存在：" + py);

            Append("[processing] mode=" + mode + " format=" + format);
            Append("[output] layout=" + outputLayout);
            var rc = RunProcess(py, args, RuntimeRoot, false, reuse);
            if (rc != 0) throw new Exception("音频处理失败，退出码 " + rc + "，请查看日志。");
        }

        int RunProcess(string exe, string args, string cwd, bool installationProcess, ReuseProfile reuse)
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
            string[] profileKeys = new string[] {
                "ASMR_PYTHON", "ASMR_V9_PYTHON", "ASMR_MODEL_ROOT",
                "ASMR_M2D_REPO", "ASMR_M2D_CHECKPOINT", "ASMR_AUDIOSETFIT_SRC", "ASMR_M2D_TORCHSCRIPT", "ASMR_ATST_REPO", "ASMR_ATST_CHECKPOINT"
            };
            foreach (var key in profileKeys) p.StartInfo.EnvironmentVariables.Remove(key);
            ApplyProfileEnvironment(p.StartInfo, reuse);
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
                Append("[pause] 停止当前环境进程时出现提示：" + ex.Message);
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

        int RunQuick(string exe, string args, int timeoutMs)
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
                if (!p.WaitForExit(timeoutMs))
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
