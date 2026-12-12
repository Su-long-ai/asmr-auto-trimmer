from __future__ import annotations

import os
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import asmr_batch_trim as trim

AUDIO_EXTS={".wav",".flac",".mp3",".m4a",".aac",".ogg",".opus",".wma"}

def main():
    root=tk.Tk()
    root.title("ASMR Auto Trimmer · NextGen")
    root.geometry("900x620")
    root.minsize(760,520)

    paths:list[str]=[]
    log_q:queue.Queue[str]=queue.Queue()

    top=tk.Frame(root)
    top.pack(fill="x",padx=12,pady=(12,6))
    tk.Label(top,text="ASMR Auto Trimmer",font=("Segoe UI",16,"bold")).pack(anchor="w")
    tk.Label(
        top,
        text="NextGen continuous-good-segment pipeline · Standard remains available as fallback",
        fg="#555",
    ).pack(anchor="w",pady=(2,0))

    controls=tk.Frame(root)
    controls.pack(fill="x",padx=12,pady=6)

    mode_var=tk.StringVar(value="nextgen")
    ttk.Label(controls,text="Mode").pack(side="left")
    mode_box=ttk.Combobox(
        controls,textvariable=mode_var,
        values=["standard","aggressive","nextgen"],state="readonly",width=14
    )
    mode_box.pack(side="left",padx=(6,16))

    format_var=tk.StringVar(value="flac")
    ttk.Label(controls,text="NextGen format").pack(side="left")
    format_box=ttk.Combobox(
        controls,textvariable=format_var,
        values=["flac","wav","m4a","mp3"],state="readonly",width=8
    )
    format_box.pack(side="left",padx=(6,16))

    listbox=tk.Listbox(root,selectmode=tk.EXTENDED,height=11)
    listbox.pack(fill="x",padx=12,pady=6)

    def refresh():
        listbox.delete(0,"end")
        for p in paths:listbox.insert("end",p)

    def add_files():
        chosen=filedialog.askopenfilenames(
            title="Select audio files",
            filetypes=[("Audio","*.wav *.flac *.mp3 *.m4a *.aac *.ogg *.opus *.wma"),("All files","*.*")]
        )
        for x in chosen:
            if x not in paths:paths.append(x)
        refresh()

    def add_folder():
        folder=filedialog.askdirectory(title="Select a folder")
        if folder and folder not in paths:
            paths.append(folder);refresh()

    def remove_selected():
        ids=list(listbox.curselection())
        for i in reversed(ids):paths.pop(i)
        refresh()

    def clear():
        paths.clear();refresh()

    for text,cmd in [
        ("Add files",add_files),("Add folder",add_folder),
        ("Remove selected",remove_selected),("Clear",clear)
    ]:
        ttk.Button(controls,text=text,command=cmd).pack(side="left",padx=3)

    log_box=tk.Text(root,height=19,wrap="word",state="disabled")
    log_box.pack(fill="both",expand=True,padx=12,pady=(6,8))

    bottom=tk.Frame(root)
    bottom.pack(fill="x",padx=12,pady=(0,12))
    status=tk.StringVar(value="Ready")
    ttk.Label(bottom,textvariable=status).pack(side="left")

    run_btn=ttk.Button(bottom,text="Run")
    run_btn.pack(side="right")

    def emit(msg):
        log_q.put(str(msg))

    def poll():
        try:
            while True:
                msg=log_q.get_nowait()
                log_box.configure(state="normal")
                log_box.insert("end",msg.rstrip()+"\n")
                log_box.see("end")
                log_box.configure(state="disabled")
        except queue.Empty:
            pass
        root.after(100,poll)

    def run_job():
        if not paths:
            messagebox.showinfo("ASMR Auto Trimmer","Add files or folders first.")
            return
        selected=list(paths)
        mode=mode_var.get()
        run_btn.configure(state="disabled")
        status.set("Processing…")
        emit(f"Mode: {mode}")
        emit(f"Inputs: {len(selected)}")

        def worker():
            try:
                trim.batch(
                    selected,log=emit,mode=mode,output_format=format_var.get()
                )
            except Exception as exc:
                emit(f"ERROR: {type(exc).__name__}: {exc}")
                root.after(0,lambda:messagebox.showerror("Processing failed",str(exc)))
            else:
                emit("Done.")
                root.after(0,lambda:messagebox.showinfo("ASMR Auto Trimmer","Processing complete."))
            finally:
                root.after(0,lambda:run_btn.configure(state="normal"))
                root.after(0,lambda:status.set("Ready"))
        threading.Thread(target=worker,daemon=True).start()

    run_btn.configure(command=run_job)
    poll()
    root.mainloop()

if __name__=="__main__":
    main()
