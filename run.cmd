@echo off
rem Double-click launcher for the P02 Medical Fact Tracer.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" %*
