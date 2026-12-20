"""Installer regression checks using only local fake commands and files."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class InstallerTests(unittest.TestCase):
    @unittest.skipUnless(os.name != "nt" and shutil.which("bash"), "Bash required")
    def test_failed_pull_is_visible_and_prevents_deploy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            existing = root / "existing"
            (existing / ".git").mkdir(parents=True)
            (existing / "deploy.sh").write_text("echo UNEXPECTED_DEPLOY\n")
            commands = root / "bin"
            commands.mkdir()
            git = commands / "git"
            git.write_text('#!/usr/bin/env bash\nprintf "simulated git pull failure\\n" >&2\nexit 37\n')
            git.chmod(0o755)
            result = subprocess.run(
                ["bash", str(ROOT / "install.sh")], cwd=ROOT, capture_output=True, text=True,
                env={**os.environ, "QWEN4_DIR": str(existing), "PATH": str(commands) + os.pathsep + os.environ["PATH"]},
            )
            self.assertEqual(result.returncode, 37, result.stdout + result.stderr)
            self.assertIn("simulated git pull failure", result.stderr)
            self.assertNotIn("UNEXPECTED_DEPLOY", result.stdout)

    @unittest.skipUnless(shutil.which("pwsh") or shutil.which("powershell"), "PowerShell required")
    def test_windows_release_launcher_sync_uses_tag_and_preserves_files(self):
        # Parse the installer and exercise only its launcher helpers. No GPU probe or download runs.
        shell = shutil.which("pwsh") or shutil.which("powershell")
        script = r'''
$ErrorActionPreference = 'Stop'
$tokens = $null
$errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile($env:QWEN4_TEST_SCRIPT, [ref]$tokens, [ref]$errors)
if ($errors.Count) { throw ($errors | Out-String) }
foreach ($name in @('Publish-LauncherFile', 'Sync-ReleaseLaunchers')) {
    $fn = $ast.Find({ param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq $name }, $true)
    if (-not $fn) { throw "Missing function $name" }
    . ([scriptblock]::Create($fn.Extent.Text))
}
$RepoOwner = 'owner'
$RepoName = 'repo'
$InstallDir = $env:QWEN4_TEST_ROOT
New-Item -ItemType Directory -Path (Join-Path $InstallDir 'tools') | Out-Null
New-Item -ItemType Directory -Path (Join-Path $InstallDir 'profiles') | Out-Null
$dest = Join-Path $InstallDir 'tools/scaffold.py'
[IO.File]::WriteAllText($dest, 'custom scaffold')
$script:failDownload = $true
$script:downloads = @()
function Invoke-WebRequest([string]$Uri, [string]$OutFile, [switch]$UseBasicParsing) {
    $script:downloads += $Uri
    if ($script:failDownload -and $Uri.EndsWith('chat_ui.html')) { throw 'simulated failure' }
    [IO.File]::WriteAllText($OutFile, "downloaded $Uri")
}
try { Sync-ReleaseLaunchers -Tag 'v1'; throw 'Expected download failure' }
catch { if ($_.Exception.Message -ne 'simulated failure') { throw } }
if ([IO.File]::ReadAllText($dest) -ne 'custom scaffold') { throw 'Existing file was overwritten on failed sync' }
$script:failDownload = $false
$script:downloads = @()
Sync-ReleaseLaunchers -Tag 'v1'
if ($script:downloads.Count -ne 5 -or @($script:downloads | Where-Object { $_ -notlike 'https://raw.githubusercontent.com/owner/repo/v1/*' }).Count) { throw 'Wrong release tag' }
$backup = @(Get-ChildItem -LiteralPath (Join-Path $InstallDir 'tools') -Filter 'scaffold.py.bak.*')
if ($backup.Count -ne 1 -or [IO.File]::ReadAllText($backup[0].FullName) -ne 'custom scaffold') { throw 'Original script missing' }
$desktop = Join-Path $InstallDir 'Start qwen4_fast.cmd'
$staged = Join-Path $InstallDir 'desktop.tmp'
[IO.File]::WriteAllText($desktop, 'custom desktop launcher')
[IO.File]::WriteAllText($staged, 'new desktop launcher')
Publish-LauncherFile -SrcFile $staged -DestFile $desktop
$backup = @(Get-ChildItem -LiteralPath $InstallDir -Filter 'Start qwen4_fast.cmd.bak.*')
if ($backup.Count -ne 1 -or [IO.File]::ReadAllText($backup[0].FullName) -ne 'custom desktop launcher') { throw 'Original desktop launcher missing' }
'''
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            test_script = root / "test.ps1"
            test_script.write_text(script, encoding="utf-8")
            result = subprocess.run(
                [shell, "-NoProfile", "-NonInteractive", "-File", str(test_script)], cwd=ROOT,
                capture_output=True, text=True,
                env={**os.environ, "QWEN4_TEST_SCRIPT": str(ROOT / "deploy.ps1"), "QWEN4_TEST_ROOT": str(root)},
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
