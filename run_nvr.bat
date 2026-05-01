@echo off
:: SafeSchool — автозапуск (NVR режим)
:: Положить этот файл в: Win+R -> shell:startup

cd /d "%~dp0"
echo [%date% %time%] SafeSchool запускается... >> autostart.log

:START
python main.py --nvr >> autostart.log 2>&1

echo [%date% %time%] SafeSchool остановлена. Перезапуск через 10 сек... >> autostart.log
timeout /t 10 /nobreak >nul

goto START
