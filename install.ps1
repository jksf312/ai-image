# 나만의 AI 스튜디오 설치: ComfyUI와 모델을 내려받아 검증한다. 중단되면 다시 실행해 이어받을 수 있다.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$root = $PSScriptRoot
$downloads = Join-Path $root 'downloads'
$portable = Join-Path $root 'ComfyUI_windows_portable'
$models = Join-Path $portable 'ComfyUI\models'
$hf = 'https://huggingface.co/Comfy-Org'
$qwen = "$hf/Qwen-Image-2.1/resolve/main"
$wan = "$hf/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files"

$chatEngine = Join-Path $root 'engine_chat'
$chatEngineUrl = 'https://github.com/ggml-org/llama.cpp/releases/download/b13146/llama-b13146-bin-win-vulkan-x64.zip'
$chatEngineSha = '58b409381586c749e74fca92e13223056a1723180e15600c27fc421a69b32257'
$chatModel = 'Qwen3.5-9B-Uncensored-HauhauCS-Aggressive'
$chatModelUrl = "https://huggingface.co/HauhauCS/$chatModel/resolve/0a41c68809d375475f954be12ba7c40efa56c2a9/$chatModel-Q4_K_M.gguf"
$chatModelSha = '2ca636d9e81d3d23ca9b60c234fe185d30ec082eeba69ce770fdb0c76559a4f5'

$comfyUrl = 'https://github.com/Comfy-Org/ComfyUI/releases/download/v0.48.0/ComfyUI_windows_portable_nvidia.7z'
$comfySha = '66356e4e1bf2271f1198c52c6b4260ed6efbc7b606c951aac53df21ab41d3d08'
$files = @(
    @{ Base = $qwen; Dir = 'diffusion_models'; Name = 'qwen_image_2.1_turbo_int8_convrot.safetensors'; Sha = '8144a0182964aa8403ad6dbc011db837304167d235161b9aabaa8532e967314c' }
    @{ Base = $qwen; Dir = 'text_encoders'; Name = 'qwen3vl_8b_int8_convrot.safetensors'; Sha = '8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f' }
    @{ Base = $qwen; Dir = 'vae'; Name = 'qwen_image_2.1_vae_bf16.safetensors'; Sha = 'bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9' }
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

<#
.SYNOPSIS
대화 엔진(llama.cpp)을 내려받아 engine_chat 폴더에 푼다. 이미 있으면 건너뛴다.
#>
function Install-ChatEngine {
    if (Test-Path -LiteralPath $chatEngine) { Write-Host '[완료됨] 대화 엔진'; return }
    $archive = Join-Path $downloads 'llama.zip'
    Get-VerifiedFile $chatEngineUrl $archive $chatEngineSha
    # 중간에 끊겨도 완료로 오인하지 않도록 임시 폴더에 푼 뒤 옮긴다.
    $temp = Join-Path $root 'extracting'
    if (Test-Path -LiteralPath $temp) { Remove-Item -LiteralPath $temp -Recurse -Force }
    Expand-Archive -LiteralPath $archive -DestinationPath $temp
    # 백신이 새 파일을 검사하는 동안에는 폴더를 옮길 수 없어 잠시 기다리며 재시도한다.
    for ($left = 29; ; $left--) {
        try { Rename-Item -LiteralPath $temp -NewName 'engine_chat'; break }
        catch { if ($left -le 0) { throw }; Start-Sleep -Seconds 2 }
    }
    Remove-Item -LiteralPath $archive -Force
}

try {
    if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
        throw 'NVIDIA GPU 드라이버를 찾을 수 없습니다. RTX 4060 Ti가 있는 PC에서 실행하고, 드라이버를 먼저 설치해 주세요.'
    }
    Write-Host ('GPU: ' + (& nvidia-smi --query-gpu=name,memory.total --format=csv,noheader))

    if (-not (Test-Path -LiteralPath $portable)) {
        $free = (New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($root))).AvailableFreeSpace / 1GB
        if ($free -lt 61) { throw ('디스크 여유 공간이 61GB 이상 필요합니다. 현재 {0:N0}GB' -f $free) }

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
    Get-VerifiedFile $chatModelUrl (Join-Path $root "models\$chatModel\$chatModel-Q4_K_M.gguf") $chatModelSha
    Install-ChatEngine
    Write-Host "`n설치가 끝났습니다. start.bat을 실행해 주세요." -ForegroundColor Green
} catch {
    Write-Host "`n[오류] $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
