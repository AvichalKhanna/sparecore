@echo off
rem Builds SpareCore engine from src\ into build\ : qwen36.exe, coli_cuda.dll and the CUDA runtime DLL it loads.
rem
rem   build.bat            everything
rem   build.bat engine     only qwen36.exe   (GCC)
rem   build.bat cuda       only coli_cuda.dll (nvcc and MSVC; several minutes)
rem
rem Needs: MSYS2 with mingw-w64 GCC (on PATH, or MSYS2_ROOT set to the MSYS2 folder), and for the CUDA part the
rem CUDA Toolkit 12.x (CUDA_PATH, set by its installer) and Visual Studio 2022 with the C++ tools.
rem With VK=1 the engine also runs Intel and AMD cards, through Vulkan: set VK=1 first. That needs the Vulkan SDK
rem (VULKAN_SDK, set by its installer), or its headers and glslc from MSYS2 with GLSLC set to glslc.
rem ARCH=native compiles for this PC's CPU. For another PC set ARCH first, for example: set ARCH=x86-64-v3
rem OUT is the folder it builds into. The release uses: set ARCH=x86-64-v3 and set OUT=%CD%\dist\bin
setlocal
cd /d "%~dp0src" || exit /b 1
if not defined OUT set "OUT=%~dp0build"
set "OBJ=%OUT%\obj"
if not exist "%OBJ%" mkdir "%OBJ%"
set "TMP=%OBJ%"
set "TEMP=%OBJ%"
if "%~1"=="" goto engine
if /i "%~1"=="engine" goto engine
if /i "%~1"=="cuda" goto cuda
echo usage: build.bat [engine^|cuda]
exit /b 2

:engine
if not defined MSYS2_ROOT if exist "%SystemDrive%\msys64\mingw64\bin\gcc.exe" set "MSYS2_ROOT=%SystemDrive%\msys64"
if defined MSYS2_ROOT set "PATH=%MSYS2_ROOT%\mingw64\bin;%PATH%"
where gcc >nul 2>nul || (echo gcc not found: install MSYS2 mingw-w64 GCC, or set MSYS2_ROOT & exit /b 1)
if not defined ARCH set "ARCH=native"
set "F=-D_FILE_OFFSET_BITS=64 -O3 -march=%ARCH% -fopenmp -Wall -Wextra -Wno-unused-parameter -Wno-misleading-indentation -Wno-unused-function -DCOLI_CUDA"
set "VKOBJ="
set "VKSRC="
if "%VK%"=="1" (
  if not defined GLSLC set "GLSLC=%VULKAN_SDK%\Bin\glslc"
  set "F=%F% -DCOLI_VULKAN"
  if defined VULKAN_SDK set "C_INCLUDE_PATH=%VULKAN_SDK%\Include"
  set "VKSRC=backend_vulkan vk_tier vk_chain"
  set VKOBJ="%OBJ%\backend_vulkan.o" "%OBJ%\vk_tier.o" "%OBJ%\vk_chain.o"
)
echo === qwen36.exe (-march=%ARCH%)
for %%f in (qwen36_tier backend_loader cu_tier omp_spin %VKSRC% qwen36) do (
  echo     %%f.c
  gcc %F% -c %%f.c -o "%OBJ%\%%f.o" || exit /b 1
)
rem omp_spin.c takes the place of GCC's OpenMP runtime: its threads wait by spinning, not by sleeping
if exist "%OBJ%\libgomp.a" del "%OBJ%\libgomp.a"
ar rcs "%OBJ%\libgomp.a" "%OBJ%\omp_spin.o" || exit /b 1
gcc %F% "%OBJ%\qwen36.o" "%OBJ%\qwen36_tier.o" "%OBJ%\backend_loader.o" "%OBJ%\cu_tier.o" %VKOBJ% -o "%OUT%\qwen36.exe" -L"%OBJ%" -lm -fopenmp -static -lpsapi -lws2_32 || exit /b 1
rem what the launcher may plan with
if "%VK%"=="1" (echo cuda vulkan> "%OUT%\backends") else (echo cuda> "%OUT%\backends")
if not "%VK%"=="1" goto shaders_done
echo === shaders
if not exist "%OUT%\shaders" mkdir "%OUT%\shaders"
for /f "eol=# tokens=1-3" %%a in (shaders\list.txt) do (
  call "%GLSLC%" --target-env=vulkan1.2 %%c shaders/%%b.comp -o "%OUT%\shaders\%%a.spv" || exit /b 1
)
:shaders_done
if /i "%~1"=="engine" goto done

:cuda
if not defined CUDA_PATH (echo CUDA_PATH is not set: install the CUDA Toolkit & exit /b 1)
if not defined CUDA_GENCODE set "CUDA_GENCODE=-gencode arch=compute_61,code=sm_61 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_89,code=compute_89"
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VS="
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%i"
if not defined VS (echo Visual Studio C++ tools not found & exit /b 1)
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
echo === coli_cuda.dll (%CUDA_GENCODE%)
"%CUDA_PATH%\bin\nvcc" -O3 -std=c++17 -ftz=false %CUDA_GENCODE% -Xcompiler=-W3 -shared -DCOLI_CUDA_BUILDING_DLL -L"%CUDA_PATH%\lib\x64" -lcudart backend_cuda.cu cuda_chain.cu cu_xb.cu backend_cuda_ink.cu -o "%OBJ%\coli_cuda.dll" || exit /b 1
move /y "%OBJ%\coli_cuda.dll" "%OUT%\" >nul || exit /b 1
copy /y "%CUDA_PATH%\bin\cudart64_*.dll" "%OUT%\" >nul || exit /b 1

:done
rmdir /s /q "%OBJ%"
echo === built into %OUT%
