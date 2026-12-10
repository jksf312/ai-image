# 나만의 AI 스튜디오 설치: ComfyUI와 모델을 내려받아 검증한다. 중단되면 다시 실행해 이어받을 수 있다.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$root = $PSScriptRoot
$downloads = Join-Path $root 'downloads'
$portable = Join-Path $root 'ComfyUI_windows_portable'
$models = Join-Path $portable 'ComfyUI\models'
$hf = 'https://huggingface.co/Comfy-Org'
$zimage = "$hf/z_image_turbo/resolve/main/split_files"
$wan = "$hf/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files"

$comfyUrl = 'https://github.com/Comfy-Org/ComfyUI/releases/download/v0.48.0/ComfyUI_windows_portable_nvidia.7z'
$comfySha = '66356e4e1bf2271f1198c52c6b4260ed6efbc7b606c951aac53df21ab41d3d08'
$files = @(
    @{ Base = $zimage; Dir = 'diffusion_models'; Name = 'z_image_turbo_int8_convrot.safetensors'; Sha = 'be517ebd47c912a5626a588e1aeea43e6be4a43c0cdcd2b48a2a780d9f358635' }
    @{ Base = $zimage; Dir = 'text_encoders'; Name = 'qwen_3_4b_fp8_mixed.safetensors'; Sha = '72450b19758172c5a7273cf7de729d1c17e7f434a104a00167624cba94f68f15' }
    @{ Base = $zimage; Dir = 'vae'; Name = 'ae.safetensors'; Sha = 'afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38' }
    @{ Base = $wan; Dir = 'diffusion_models'; Name = 'wan2.2_ti2v_5B_fp16.safetensors'; Sha = '456f901338bd9eadbded3828b819109a9b68e8a525ca5cf8d0049a69fcfeca1e' }
    @{ Base = $wan; Dir = 'text_encoders'; Name = 'umt5_xxl_fp8_e4m3fn_scaled.safetensors'; Sha = 'c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68' }
    @{ Base = $wan; Dir = 'vae'; Name = 'wan2.2_vae.safetensors'; Sha = 'e40321bd36b9709991dae2530eb4ac303dd168276980d3e9bc4b6e2b75fed156' }
)

<#
.SYNOPSIS
파일을 이어받기로 내려받고 SHA256을 확인한다. 검증된 파일만 최종 이름을 갖는다.
.PARAMETER Url
내려받을 주소
.PARAMETER Path
저장할 최종 경로
.PARAMETER Sha
기대하는 SHA256 값
#>
function Get-VerifiedFile([string]$Url, [string]$Path, [string]$Sha) {
    $name = Split-Path $Path -Leaf
    if (Test-Path -LiteralPath $Path) { Write-Host "[완료됨] $name"; return }
    New-Item -ItemType Directory -Force (Split-Path $Path) | Out-Null
    $part = "$Path.part"
    Write-Host "[다운로드] $name"
    # 다 받은 뒤 이름 변경 전에 끊긴 경우, 다시 받지 않고 그대로 사용한다.
    $done = (Test-Path -LiteralPath $part) -and ((Get-FileHash -LiteralPath $part -Algorithm SHA256).Hash -eq $Sha)
    if (-not $done) {
        & curl.exe --fail --location --retry 5 --retry-delay 3 --continue-at - --progress-bar --output $part $Url
        if ($LASTEXITCODE -ne 0) { throw "$name 다운로드 실패 (curl 코드 $LASTEXITCODE). install.bat을 다시 실행하면 이어받습니다." }
        Write-Host '  파일 검증 중...'
        if ((Get-FileHash -LiteralPath $part -Algorithm SHA256).Hash -ne $Sha) {
            Remove-Item -LiteralPath $part -Force
            throw "$name 파일이 손상되었습니다. install.bat을 다시 실행해 주세요."
        }
    }
    Move-Item -LiteralPath $part -Destination $Path
}

try {
    if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
        throw 'NVIDIA GPU 드라이버를 찾을 수 없습니다. RTX 4060 Ti가 있는 PC에서 실행하고, 드라이버를 먼저 설치해 주세요.'
    }
    Write-Host ('GPU: ' + (& nvidia-smi --query-gpu=name,memory.total --format=csv,noheader))

    if (-not (Test-Path -LiteralPath $portable)) {
        $free = (New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($root))).AvailableFreeSpace / 1GB
        if ($free -lt 50) { throw ('디스크 여유 공간이 50GB 이상 필요합니다. 현재 {0:N0}GB' -f $free) }

        $archive = Join-Path $downloads 'ComfyUI_windows_portable_nvidia.7z'
        Get-VerifiedFile $comfyUrl $archive $comfySha
        $sevenZip = Join-Path $env:ProgramFiles '7-Zip\7z.exe'
        if (-not (Test-Path -LiteralPath $sevenZip)) {
            $sevenZip = Join-Path $downloads '7zr.exe'
            Invoke-WebRequest 'https://www.7-zip.org/a/7zr.exe' -OutFile $sevenZip -UseBasicParsing
        }
        Write-Host '[압축 해제] ComfyUI'
        # 중간에 끊겨도 완료로 오인하지 않도록 임시 폴더에 푼 뒤 옮긴다.
        $temp = Join-Path $root 'extracting'
        if (Test-Path -LiteralPath $temp) { Remove-Item -LiteralPath $temp -Recurse -Force }
        & $sevenZip x $archive "-o$temp" -y | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "압축 해제 실패 (코드 $LASTEXITCODE)" }
        Move-Item -LiteralPath (Join-Path $temp 'ComfyUI_windows_portable') -Destination $portable
        Remove-Item -LiteralPath $temp -Recurse -Force
        Remove-Item -LiteralPath $archive -Force
    }
    foreach ($f in $files) {
        Get-VerifiedFile "$($f.Base)/$($f.Dir)/$($f.Name)" (Join-Path $models "$($f.Dir)\$($f.Name)") $f.Sha
    }
    Write-Host "`n설치가 끝났습니다. start.bat을 실행해 주세요." -ForegroundColor Green
} catch {
    Write-Host "`n[오류] $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
