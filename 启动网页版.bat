@echo off
chcp 65001 >nul
title 田间害虫识别 - 本地服务
cd /d "C:\Users\81482\Desktop\青科赛"
echo.
echo   正在启动服务（含大模型 API 代理）...
echo   请在浏览器打开: http://localhost:8000
echo   （关闭本窗口即可停止服务）
echo.
start "" http://localhost:8000
python server.py
