# Grab a small JPEG-ish screenshot of BlueStacks into calib\now.png (half size for quick viewing)
param([string]$tap = "", [int]$wait = 0)
$adb = "C:\Program Files\BlueStacks_nxt\HD-Adb.exe"
if ($tap) { $x, $y = $tap.Split(","); & $adb -s 127.0.0.1:5555 shell input tap $x $y; }
if ($wait) { Start-Sleep -Milliseconds $wait }
& $adb -s 127.0.0.1:5555 shell screencap -p /sdcard/s.png
& $adb -s 127.0.0.1:5555 pull /sdcard/s.png calib\full.png | Out-Null
py -3.13 -c "from PIL import Image; im=Image.open(r'calib\full.png'); im.resize((450,800)).save(r'calib\now.png')"
