# Installation & Setup Guide (macOS)

## Step 1: Check if Python is installed

Open **Terminal** and run:

```bash
python3 --version
```

If a version number is displayed, Python is already installed. You can skip to **Step 3**.

---

## Step 2: Install Python (if needed)

Download the latest version of Python from:

**https://www.python.org/downloads/macos/**

Run the installer and keep the default installation options.

Once the installation is complete, repeat **Step 1** to verify that Python was installed successfully.

---

## Step 3: Download the project

1. Click the green **Code** button on https://github.com/appodoom/inference-cli.
2. Select **Download ZIP**.
3. Once the download finishes, extract the ZIP file to your Desktop (or any location you prefer).

---

## Step 4: Create a virtual environment

Open the extracted project folder.

Right-click inside the folder and select **New Terminal at Folder**

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

If everything worked correctly, your terminal prompt should now begin with:

```text
(.venv)
```

---

## Step 5: Install the required packages

With the virtual environment activated, run:

```bash
pip3 install numpy==2.4.6 torch==2.12.1 librosa==0.11.0 soundfile==0.13.1
```

This may take a few minutes depending on your internet connection.

---

## Step 6: Download the model

Download **best.pt** from the provided Google Drive link.

Move the file into the project's main folder (the same folder that contains `main.py`).

---

## Step 7: Run the application

Make sure your virtual environment is active. If you don't see `(.venv)` in your terminal, activate it again:

```bash
source .venv/bin/activate
```

Then start the program:

```bash
python3 main.py
```

---

## Step 8: Customize the application

You can edit `settings.py` to adjust parameters such as:

* Amplitude
* Tempo
* Number of output cycles
* Other model-related settings

To change the input, edit `input.txt` using the format we discussed.

Enjoy!
