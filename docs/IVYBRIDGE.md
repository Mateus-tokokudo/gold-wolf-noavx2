# Gold Wolf sem AVX2 (Ivy Bridge / Xeon E5 v2)

Fork do [bymsec/gold-wolf](https://github.com/bymsec/gold-wolf) (mesmo autor
do Old Wolf / victory-rx580; linhagem VIctory de Marvisak) para CPUs
pré-Haswell sem AVX2/FMA/BMI2 — ex.: Xeon E5-2650 v2 + RX 580 2048SP.
Licença GPL-3.0-or-later, como o upstream. Versão modificada.

## O que o Gold Wolf é (e o que não é)

- Roda a build Xbox Series do jogo na RX 580 em **Vulkan nativo** (sem camada
  D3D12, sem mesh shaders), no **Windows 10/11**: `GoldWolf.exe` (launcher
  .NET/WPF) + `engine/oldwolf.exe` (runtime Rust).
- **Não é Linux nativo.** O `LINUX_GUIDE.md` do repo é um guia comunitário do
  Simo-RX580/Old Wolf via victory-proton, não do Gold Wolf. No Nobara/Linux o
  caminho é rodar este mesmo pacote win64 via **Proton/Wine** (Vulkan da RX 580
  pelo RADV); isso não foi testado neste fork ainda — primeiro teste é no
  Windows, onde o upstream é testado.
- Requisitos do upstream continuam valendo, menos o AVX2: RX 580 8 GB, SSD,
  driver com Vulkan 1.3, **32 GB de RAM recomendados** (16 GB funciona apertado
  segundo o upstream; com 20 GB, espere aperto — qualidade Potato/render 50%
  se travar em cutscene).

## Onde o AVX2 era exigido (e o que mudou)

1. **Código do título** (Zen 2): traduzido em tempo de execução pelo
   tradutor Ivy Bridge em `crates/victory-loader/src/ivy_bridge.rs` +
   `ivy_bridge_rewriter.rs` (porte do unlarp-ivybridge, de allydevs0,
   GPL-3.0, via vodka-legacy-rx580/victory-rx580-noavx2): AVX2/FMA/BMI1/BMI2/
   LZCNT/TZCNT/MOVBE/CLWB/CLZERO/MONITORX → AVX1/SSE/GPR, com trampolines em
   slabs perto da imagem e fallback `ud2` emulado (`ud2_traps.rs`, ligado no
   handler de instrução ilegal do `console_insn.rs`). Roda no exe do título,
   nas DLLs do título e nas DLLs tardias (LoadLibrary), depois de todos os
   hooks/patches e antes de qualquer thread do título. Em CPU com tudo, é
   no-op.
2. **Trava no runtime**: `crates/oldwolf/src/title.rs` exigia AVX2 e
   `apps/victory/src/run.rs` idem — agora aceitam o tradutor ligado.
3. **Build do runtime**: `.cargo/config.toml` era `target-cpu=x86-64-v3`
   (AVX2/BMI2/FMA no próprio runtime) — agora `target-cpu=ivybridge`.
   Caminhos AVX2 do runtime já eram runtime-dispatched (safecopy ganhou o
   fallback SSE2 do victory-rx580; spans/table cai para escalar sozinho).
4. **Launcher**: `HardwareCheck.cs` bloqueava sem AVX2 — agora é aviso.

Desligar o tradutor (A/B): `GOLDWOLF_IVY_BRIDGE=0` (aceita também o antigo
`VICTORY_IVY_BRIDGE=0`). Sem AVX2 e com o tradutor desligado, volta o erro
claro de antes.

## Build / CI

O workflow fica em `ci/build-windows-ivybridge.yml` (o app do GitHub não
escreve em `.github/workflows/`). **Nenhum build roda até mover o arquivo
para `.github/workflows/build-windows-ivybridge.yml`** na main e rodar
manualmente. Ele baixa o `dxc.exe`, roda os testes do tradutor, compila
`oldwolf` + `victory` e empacota com `launcher/package.ps1`, gerando o
artefato com `GoldWolf-win-x64.zip`.

Build manual (Windows): Rust do `rust-toolchain.toml` + `dxc.exe` 1.9,
`$env:OLDWOLF_DXC="C:\path\to\dxc.exe"`, `cargo build --release -p oldwolf`.

## Primeiro teste (Windows, Xeon + RX 580)

1. Baixar o artefato, extrair `GoldWolf-win-x64.zip` numa pasta vazia no SSD.
2. Abrir `GoldWolf.exe`, escolher a pasta do jogo. O aviso "No AVX2 (Ivy
   Bridge translator)" é esperado e não bloqueia.
3. **Prepare shaders** (uma vez por placa/driver/versão; no upstream levou
   ~14 min num i5-9600K — no Xeon deve demorar mais).
4. **Play**, com o launcher aberto. No log do engine devem aparecer
   `ivy-bridge host lacks AVX2...` e uma linha `ivy-bridge <nome>: N
   translated (...)` por imagem. Mandar esse log + o que apareceu na tela.
