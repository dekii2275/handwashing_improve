# Create an isolated portable Python 3.10 environment on Windows.
$ErrorActionPreference = 'Stop'
$workspacePath = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$environmentPath = [IO.Path]::GetFullPath((Join-Path $workspacePath '.venv-wilor'))
if (-not $environmentPath.StartsWith($workspacePath + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'WiLoR environment must stay inside the project'
}
$pythonPath = Join-Path $environmentPath 'python.exe'
$downloadPath = Join-Path $workspacePath '.runtime\downloads'
New-Item -ItemType Directory -Path $downloadPath -Force | Out-Null

if (-not (Test-Path -LiteralPath $pythonPath)) {
    if (Test-Path -LiteralPath $environmentPath) {
        throw 'An incomplete environment exists. Inspect it before running setup again.'
    }
    $pythonArchive = Join-Path $downloadPath 'python-3.10.11-embed-amd64.zip'
    Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/3.10.11/python-3.10.11-embed-amd64.zip' -OutFile $pythonArchive -UseBasicParsing
    $expectedArchiveHash = '608619f8619075629c9c69f361352a0da6ed7e62f83a0e19c63e0ea32eb7629d'
    if ((Get-FileHash -LiteralPath $pythonArchive -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expectedArchiveHash) {
        throw 'Python archive SHA-256 does not match the verified distribution'
    }
    Expand-Archive -LiteralPath $pythonArchive -DestinationPath $environmentPath
    New-Item -ItemType Directory -Path (Join-Path $environmentPath 'Lib\site-packages') -Force | Out-Null
    $pathLines = @('python310.zip', '.', 'Lib/site-packages', '../third_party/WiLoR', '../', 'import site')
    Set-Content -LiteralPath (Join-Path $environmentPath 'python310._pth') -Value $pathLines -Encoding ASCII
}
& $pythonPath -c 'import sys; assert sys.version_info[:2] == (3, 10), sys.version'
if ($LASTEXITCODE -ne 0) { throw 'Python 3.10 is required in .venv-wilor' }

& $pythonPath -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('pip') else 1)"
if ($LASTEXITCODE -ne 0) {
    $bootstrapPath = Join-Path $downloadPath 'get-pip-wilor.py'
    Invoke-WebRequest -Uri 'https://bootstrap.pypa.io/get-pip.py' -OutFile $bootstrapPath -UseBasicParsing
    & $pythonPath $bootstrapPath --target (Join-Path $environmentPath 'Lib\site-packages') 'pip==25.3' 'setuptools==69.5.1' 'wheel==0.43.0'
    if ($LASTEXITCODE -ne 0) { throw 'Could not bootstrap pip' }
}
& $pythonPath -m pip install 'pip==25.3' 'setuptools==69.5.1' 'wheel==0.43.0'
if ($LASTEXITCODE -ne 0) { throw 'Could not prepare installation tools' }
& $pythonPath -m pip install -r (Join-Path $PSScriptRoot 'requirements-inference.txt')
if ($LASTEXITCODE -ne 0) { throw 'Could not install WiLoR inference requirements' }
& $pythonPath -m pip install --no-build-isolation 'chumpy==0.70'
if ($LASTEXITCODE -ne 0) { throw 'Could not install chumpy' }
& $pythonPath -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency check failed' }
Write-Output 'WiLoR environment prepared. Run run_wilor.bat integrations/wilor/manage.py check next.'
