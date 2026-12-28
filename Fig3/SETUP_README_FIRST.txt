#
# Linux/macos using bash/zsh
#

unzip code_minus_eminus.zip 
cd code_minus_eminus
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
pip install eminus threadpoolctl matplotlib pytest

#
# Windows PowerShell
#

Expand-Archive code_minus_eminus.zip
Set-Location code_minus_eminus
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install eminus threadpoolctl matplotlib pytest

#
# then common
# run .py files 
#
