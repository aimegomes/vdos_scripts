#!/bin/bash

set -e

# Ativar ambiente virtual
source ~/simven/bin/activate

# Criar diretório de saída
mkdir -p data_vtcf_vdos

# Definir cores para output (opcional)
GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}========================================${NC}"
echo -e "${GREEN}Running VTCF/VDOS Analysis (Direct Method)${NC}"
echo -e "${BLUE}========================================${NC}"

# Executar o programa de VTCF/VDOS (método direto)
python3 vdos.py \
  --config dat.data \
  --traj lammpstrj \
  --outdir data_vtcf_vdos \
  --dt-fs 10 \
  --max-lag 50 \
  --stride 1 


echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}VTCF/VDOS Analysis Completed!${NC}"
echo -e "${GREEN}Results saved in: data_vtcf_vdos/${NC}"
echo -e "${BLUE}========================================${NC}"
