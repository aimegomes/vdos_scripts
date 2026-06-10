#!/bin/bash

set -e

# Ativar ambiente virtual
source ~/simven/bin/activate

# Criar diretório de saída
mkdir -p data_msd

# Definir cores para output (opcional)
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${BLUE}========================================${NC}"
echo -e "${GREEN}Running MSD Analysis (Mean Square Displacement)${NC}"
echo -e "${BLUE}========================================${NC}"

# Executar o programa de MSD
# Opções disponíveis:
# --config    : arquivo de estrutura LAMMPS (dat.data)
# --traj      : trajetória LAMMPS dump
# --outdir    : diretório de saída
# --dt-fs     : passo de tempo em femtossegundos
# --max-lag   : máximo lag para MSD (opcional)
# --stride    : usar a cada N frames
# --method    : "direct" (padrão) ou "fft" (mais rápido)
# --temperature: temperatura em K (opcional, só para informação)

python3 msd.py \
  --config dat.data \
  --traj dump_methane_unwrapped.lammps \
  --outdir data_msd \
  --dt-fs 5 \
  --max-lag 300 \
  --stride 50 \
  --frame-batch 999999  

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}MSD Analysis Completed!${NC}"
echo -e "${GREEN}Results saved in: data_msd/${NC}"
echo -e "${BLUE}========================================${NC}"

# Mostrar resumo dos resultados
echo -e "\n${YELLOW}Summary of Diffusivity Coefficients:${NC}"
if [ -f data_msd/diffusivity_summary.txt ]; then
    cat data_msd/diffusivity_summary.txt
else
    echo -e "${YELLOW}No summary file found. Check if calculation completed successfully.${NC}"
fi

echo -e "\n${BLUE}Files generated:${NC}"
ls -lh data_msd/ | grep -E "msd_type|diffusivity_summary|msd_plot"

echo -e "\n${GREEN}To visualize MSD for a specific atom type:${NC}"
echo -e "  ${YELLOW}cat data_msd/msd_type_1.txt${NC}"
echo -e "  ${YELLOW}gnuplot -p -e \"plot 'data_msd/msd_type_1.txt' using 1:2 with lines\"${NC}"
