import tkinter as tk

root = tk.Tk()
root.title("Test Window")

label = tk.Label(root, text="Hello from Tkinter!", font=("TkDefaultFont", 16))
label.pack(padx=20, pady=20)

root.mainloop()
