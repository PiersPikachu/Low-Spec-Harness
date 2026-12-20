@echo off
rem nvfp4_check.bat - NVFP4 / FP8 checkpoints on every engine path, on tiny fixtures in the release layouts
rem   (data\test_vaults\nvfp4_src: ModelOpt and compressed-tensors dense, Qwen3-MoE, both gpt-oss expert stacks, a
rem   gpt-oss with NVFP4 attention, NVIDIA- and RedHatAI-style Qwen4 with FP8 tensors; made by tools\nvfp4\mk_*.py).
rem   Each has a bf16 twin holding exactly its dequantized weights. Packs both, compares every packed byte with the
rem   source, then runs the low-bit vault on the CPU and on each GPU path against the twin on the CPU.
rem   Needs Python (no packages).
setlocal
cd /d "%~dp0..\.."
set "ROOT=%CD%\"
if not exist data\logs mkdir data\logs
set "LOG=data\logs\nvfp4_check_log.txt"
set "SRC=data\test_vaults\nvfp4_src"
set "V=data\test_vaults\nvfp4"
set "CUBE=target\release\cube.exe"
call "%ROOT%tools\storage_optimizer\find_py.bat"
if not defined PY (
  echo no Python found > "%LOG%"
  type "%LOG%"
  goto :end
)
if not exist "%SRC%\dense_mo\model.safetensors" (
  echo fixtures missing: %SRC% > "%LOG%"
  type "%LOG%"
  goto :end
)
if not exist "%V%" mkdir "%V%"
echo == nvfp4_check %date% %time% == > "%LOG%"
echo [%time%] pack + verify-source + check (16 checkpoints)
for %%F in (dense_mo dense_ct qmoe_mo gpt_rm gpt_im gpt_ctattn q4_nv q4_rh) do (
  echo   %%F
  echo == pack %%F and %%F_twin == >> "%LOG%"
  if exist "%V%\%%F" rmdir /s /q "%V%\%%F"
  if exist "%V%\%%F_twin" rmdir /s /q "%V%\%%F_twin"
  "%CUBE%" pack "%SRC%\%%F" "%V%\%%F" > "%V%\%%F.pack.txt" 2>&1
  findstr /c:"packed " "%V%\%%F.pack.txt" >> "%LOG%" || type "%V%\%%F.pack.txt" >> "%LOG%"
  "%CUBE%" pack "%SRC%\%%F_twin" "%V%\%%F_twin" > "%V%\%%F_twin.pack.txt" 2>&1
  findstr /c:"packed " "%V%\%%F_twin.pack.txt" >> "%LOG%" || type "%V%\%%F_twin.pack.txt" >> "%LOG%"
  "%CUBE%" verify-source "%V%\%%F" "%SRC%\%%F" >> "%LOG%" 2>&1
  "%CUBE%" check "%V%\%%F" --decode >> "%LOG%" 2>&1
)
echo [%time%] CPU engine vs the bf16 twins
echo == CPU: low-bit vault vs bf16 twin == >> "%LOG%"
for %%F in (dense_mo dense_ct qmoe_mo gpt_rm gpt_im gpt_ctattn q4_nv q4_rh) do (
  "%PY%" tools\nvfp4\cmp.py "%CUBE%" "%V%\%%F" "" "%V%\%%F_twin" "" --name "CPU %%F" >> "%LOG%" 2>&1
)
echo [%time%] GPU paths vs the twins on the CPU
echo == GPU: low-bit vault on a GPU path vs bf16 twin on the CPU == >> "%LOG%"
"%PY%" tools\nvfp4\cmp.py "%CUBE%" "%V%\dense_mo" "--gpu" "%V%\dense_mo_twin" "" --name "GPU-resident dense, ModelOpt (NVFP4 + FP8 per row + NVFP4 lm_head)" >> "%LOG%" 2>&1
"%PY%" tools\nvfp4\cmp.py "%CUBE%" "%V%\dense_ct" "--gpu" "%V%\dense_ct_twin" "" --name "GPU-resident dense, compressed-tensors (NVFP4 embedding, FP8 lm_head)" >> "%LOG%" 2>&1
"%PY%" tools\nvfp4\cmp.py "%CUBE%" "%V%\dense_mo" "--gpu-layers 1" "%V%\dense_mo_twin" "" --name "split mode (1 layer on the GPU), ModelOpt" >> "%LOG%" 2>&1
"%PY%" tools\nvfp4\cmp.py "%CUBE%" "%V%\dense_ct" "--gpu-offload --resident-mb 0" "%V%\dense_ct_twin" "" --name "matrix offload, streamed, compressed-tensors" >> "%LOG%" 2>&1
"%PY%" tools\nvfp4\cmp.py "%CUBE%" "%V%\qmoe_mo" "--gpu --expert-mb 0.001" "%V%\qmoe_mo_twin" "" --name "Qwen3-MoE VRAM expert tier (NVFP4 experts) + GPU output layer" >> "%LOG%" 2>&1
"%PY%" tools\nvfp4\cmp.py "%CUBE%" "%V%\gpt_rm" "--gpu --expert-mb 0.001" "%V%\gpt_rm_twin" "" --name "gpt-oss VRAM expert tier (nvf_mv), row-major stack" >> "%LOG%" 2>&1
"%PY%" tools\nvfp4\cmp.py "%CUBE%" "%V%\gpt_im" "--gpu --expert-mb 0.001" "%V%\gpt_im_twin" "" --name "gpt-oss VRAM expert tier (nvf_mv), input-major stack" >> "%LOG%" 2>&1
"%PY%" tools\nvfp4\cmp.py "%CUBE%" "%V%\gpt_ctattn" "--gpu" "%V%\gpt_ctattn_twin" "" --name "gpt-oss, NVFP4 attention, GPU output layer" >> "%LOG%" 2>&1
"%PY%" tools\nvfp4\cmp.py "%CUBE%" "%V%\q4_nv" "--gpu --expert-mb 0.001" "%V%\q4_nv_twin" "" --name "Qwen4 NVIDIA layout (FP8 n-gram tables), VRAM tiers" >> "%LOG%" 2>&1
"%PY%" tools\nvfp4\cmp.py "%CUBE%" "%V%\q4_rh" "--gpu --expert-mb 0.001" "%V%\q4_rh_twin" "" --name "Qwen4 RedHatAI layout (FP8 per row), VRAM tiers" >> "%LOG%" 2>&1
echo [%time%] gpt-oss device forward (fp16, hgemm_nv / hgemv_nv)
echo == gpt-oss device forward (fp16 activations: logits decide, tokens reported) == >> "%LOG%"
"%PY%" tools\nvfp4\cmp.py "%CUBE%" "%V%\gpt_rm" "--gpu-lm" "%V%\gpt_rm_twin" "" --tol 2e-2 --nogreedy --name "device forward, row-major NVFP4 stack" >> "%LOG%" 2>&1
"%PY%" tools\nvfp4\cmp.py "%CUBE%" "%V%\gpt_im" "--gpu-lm" "%V%\gpt_im_twin" "" --tol 2e-2 --nogreedy --name "device forward, input-major NVFP4 stack" >> "%LOG%" 2>&1
echo [%time%] KV rebuild (kernel checks, then fast and precise rebuild vs a CPU prefill)
echo == KV rebuild, gpt_rm == >> "%LOG%"
"%CUBE%" rebuild "%V%\gpt_rm" --tokens 48 --check 48 --modes fast,precise --ref "%V%\gpt_rm_rbref.bin" --no-prof >> "%LOG%" 2>&1
echo == KV rebuild, gpt_im == >> "%LOG%"
"%CUBE%" rebuild "%V%\gpt_im" --tokens 48 --check 48 --modes fast,precise --ref "%V%\gpt_im_rbref.bin" --no-prof >> "%LOG%" 2>&1
echo [%time%] done
echo == summary == >> "%LOG%"
findstr /c:"verify-source:" /c:"-> FAIL" /c:"error:" /c:"-> FAR" "%LOG%" > "%V%\summary.txt"
type "%V%\summary.txt" >> "%LOG%"
type "%LOG%"
:end
if not defined CUBE_NOPAUSE pause
