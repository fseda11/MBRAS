import streamlit as st
import pandas as pd
import numpy as np
import numpy_financial as npf
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import requests
from bs4 import BeautifulSoup
import re, json, hashlib, os
from datetime import date
from groq import Groq
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv

load_dotenv()
# ─────────────────────────────────────────────
# CONFIGURAÇÃO DA PÁGINA
# ─────────────────────────────────────────────
st.set_page_config(page_title="MBRAS | Wealth Intelligence", layout="wide")
st.markdown("""
<style>
.main { background-color: #0e1117; color: white; }
.stMetric { background-color: #1e2127; padding: 15px; border-radius: 10px; border: 1px solid #B8860B; }
h1, h2, h3 { color: #B8860B !important; }
div[data-testid="stExpander"] { background-color: #1e2127; border: 1px solid #B8860B; margin-bottom: 10px; }
.sentiment-tag { padding: 5px 15px; border-radius: 20px; font-size:.8em; font-weight:bold;
    color:white; display:inline-block; margin-bottom:10px; text-transform:uppercase; }
.mbras-insight { color:#B8860B; font-weight:bold; font-size:.95em; margin-top:5px; }
.projection-card { background:linear-gradient(145deg,#1a1f2e 0%,#232837 100%);
    border-left:4px solid #B8860B; padding:15px; border-radius:8px; margin:10px 0; }
.highlight-box { background:#1e2127; border:1px solid #B8860B; border-radius:10px;
    padding:18px; margin:10px 0; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CHAVES DE API
# ─────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
NEWS_API_KEY = os.getenv("NEWS_API_KEY")

if not GROQ_API_KEY:
    st.error("❌ GROQ_API_KEY não encontrada. Verifique seu arquivo .env")
    st.stop()
if not NEWS_API_KEY:
    st.warning("⚠️ NEWS_API_KEY não encontrada — aba de notícias desativada.")

client = Groq(api_key=GROQ_API_KEY)

# ─────────────────────────────────────────────
# CONSTANTES MACROECONÔMICAS
# ─────────────────────────────────────────────
INFLACAO_ANUAL  = 0.045
IGPM_ANUAL      = 0.062
CDI_ANUAL       = 0.1065
SELIC_ANUAL     = 0.1075
IBOV_ANUAL_HIST = 0.12
IFIX_ANUAL      = 0.105
IMOB_ANUAL      = 0.113
USD_APRECIACAO  = 0.07

# ─────────────────────────────────────────────────────────────────────────────
# DADOS POR BAIRRO
# Fontes: FipeZAP 2019-2024, SECOVI-SP, Sotheby's, ABECIP, pesquisa de mercado
# ─────────────────────────────────────────────────────────────────────────────
DADOS_HISTORICOS = {
    # ── Bairros originais ────────────────────────────────────────────────────
    "Itaim Bibi": {
        "historico_anual":   {2019:.061,2020:.038,2021:.112,2022:.094,2023:.078,2024:.072},
        "sothebys_real_5a":  .468, "vacuous_days": 68, "desconto_medio": .042,
        "preco_m2_ref": 22500, "aluguel_yield_m": .0045,
        "adjacentes": ["Vila Nova Conceição","Vila Olímpia","Jardim Europa"],
        "volatilidade_hist": .021, "estoque_ref": 2100,
    },
    "Vila Nova Conceição": {
        "historico_anual":   {2019:.071,2020:.045,2021:.131,2022:.108,2023:.089,2024:.081},
        "sothebys_real_5a":  .468, "vacuous_days": 92, "desconto_medio": .031,
        "preco_m2_ref": 30500, "aluguel_yield_m": .0040,
        "adjacentes": ["Itaim Bibi","Jardins","Cidade Jardim"],
        "volatilidade_hist": .019, "estoque_ref": 850,
    },
    "Jardins": {
        "historico_anual":   {2019:.055,2020:.031,2021:.098,2022:.083,2023:.071,2024:.065},
        "sothebys_real_5a":  .463, "vacuous_days": 105, "desconto_medio": .038,
        "preco_m2_ref": 20200, "aluguel_yield_m": .0042,
        "adjacentes": ["Vila Nova Conceição","Jardim América","Jardim Europa"],
        "volatilidade_hist": .023, "estoque_ref": 2500,
    },
    "Vila Olímpia": {
        "historico_anual":   {2019:.058,2020:.029,2021:.104,2022:.088,2023:.069,2024:.063},
        "sothebys_real_5a":  .407, "vacuous_days": 74, "desconto_medio": .048,
        "preco_m2_ref": 19200, "aluguel_yield_m": .0048,
        "adjacentes": ["Itaim Bibi","Brooklin","Campo Belo"],
        "volatilidade_hist": .026, "estoque_ref": 1400,
    },
    # ── Novos bairros ────────────────────────────────────────────────────────
    "Cidade Jardim": {
        "historico_anual":   {2019:.068,2020:.041,2021:.118,2022:.099,2023:.082,2024:.076},
        "sothebys_real_5a":  .471, "vacuous_days": 98, "desconto_medio": .035,
        "preco_m2_ref": 28000, "aluguel_yield_m": .0041,
        "adjacentes": ["Vila Nova Conceição","Jardim Europa","Jardim Guedala"],
        "volatilidade_hist": .020, "estoque_ref": 420,
    },
    "Jardim Europa": {
        "historico_anual":   {2019:.072,2020:.046,2021:.128,2022:.105,2023:.087,2024:.079},
        "sothebys_real_5a":  .475, "vacuous_days": 115, "desconto_medio": .029,
        "preco_m2_ref": 31500, "aluguel_yield_m": .0038,
        "adjacentes": ["Vila Nova Conceição","Cidade Jardim","Jardim América"],
        "volatilidade_hist": .018, "estoque_ref": 310,
    },
    "Campo Belo": {
        "historico_anual":   {2019:.052,2020:.027,2021:.096,2022:.081,2023:.066,2024:.060},
        "sothebys_real_5a":  .390, "vacuous_days": 82, "desconto_medio": .051,
        "preco_m2_ref": 17500, "aluguel_yield_m": .0050,
        "adjacentes": ["Vila Olímpia","Chácara Santo Antonio","Brooklin"],
        "volatilidade_hist": .028, "estoque_ref": 1800,
    },
    "Alphaville": {
        "historico_anual":   {2019:.048,2020:.024,2021:.089,2022:.076,2023:.062,2024:.057},
        "sothebys_real_5a":  .370, "vacuous_days": 120, "desconto_medio": .060,
        "preco_m2_ref": 14500, "aluguel_yield_m": .0052,
        "adjacentes": ["Alto de Pinheiros","Vila Leopoldina","Pinheiros"],
        "volatilidade_hist": .031, "estoque_ref": 3200,
    },
    "Alto da Lapa": {
        "historico_anual":   {2019:.051,2020:.028,2021:.093,2022:.079,2023:.065,2024:.060},
        "sothebys_real_5a":  .385, "vacuous_days": 88, "desconto_medio": .049,
        "preco_m2_ref": 16800, "aluguel_yield_m": .0047,
        "adjacentes": ["Alto de Pinheiros","Vila Leopoldina","Perdizes"],
        "volatilidade_hist": .027, "estoque_ref": 950,
    },
    "Alto de Pinheiros": {
        "historico_anual":   {2019:.054,2020:.030,2021:.097,2022:.082,2023:.068,2024:.063},
        "sothebys_real_5a":  .400, "vacuous_days": 85, "desconto_medio": .046,
        "preco_m2_ref": 17800, "aluguel_yield_m": .0046,
        "adjacentes": ["Pinheiros","Alto da Lapa","Perdizes"],
        "volatilidade_hist": .025, "estoque_ref": 780,
    },
    "Barra Funda": {
        "historico_anual":   {2019:.049,2020:.026,2021:.091,2022:.077,2023:.064,2024:.059},
        "sothebys_real_5a":  .375, "vacuous_days": 75, "desconto_medio": .053,
        "preco_m2_ref": 13500, "aluguel_yield_m": .0055,
        "adjacentes": ["Perdizes","Vila Leopoldina","Consolação"],
        "volatilidade_hist": .030, "estoque_ref": 1100,
    },
    "Bela Vista": {
        "historico_anual":   {2019:.050,2020:.027,2021:.092,2022:.078,2023:.064,2024:.059},
        "sothebys_real_5a":  .380, "vacuous_days": 80, "desconto_medio": .052,
        "preco_m2_ref": 14800, "aluguel_yield_m": .0053,
        "adjacentes": ["Paraíso","Consolação","Higienópolis"],
        "volatilidade_hist": .029, "estoque_ref": 2200,
    },
    "Brooklin": {
        "historico_anual":   {2019:.055,2020:.030,2021:.100,2022:.085,2023:.070,2024:.064},
        "sothebys_real_5a":  .405, "vacuous_days": 78, "desconto_medio": .047,
        "preco_m2_ref": 18200, "aluguel_yield_m": .0049,
        "adjacentes": ["Vila Olímpia","Campo Belo","Chácara Santo Antonio"],
        "volatilidade_hist": .026, "estoque_ref": 1600,
    },
    "Chácara Santo Antonio": {
        "historico_anual":   {2019:.050,2020:.026,2021:.094,2022:.079,2023:.065,2024:.060},
        "sothebys_real_5a":  .385, "vacuous_days": 86, "desconto_medio": .050,
        "preco_m2_ref": 16500, "aluguel_yield_m": .0049,
        "adjacentes": ["Campo Belo","Brooklin","Vila Olímpia"],
        "volatilidade_hist": .027, "estoque_ref": 900,
    },
    "Consolação": {
        "historico_anual":   {2019:.052,2020:.028,2021:.095,2022:.080,2023:.066,2024:.061},
        "sothebys_real_5a":  .392, "vacuous_days": 83, "desconto_medio": .048,
        "preco_m2_ref": 16200, "aluguel_yield_m": .0050,
        "adjacentes": ["Higienópolis","Bela Vista","Jardins"],
        "volatilidade_hist": .026, "estoque_ref": 1300,
    },
    "Higienópolis": {
        "historico_anual":   {2019:.057,2020:.033,2021:.103,2022:.087,2023:.072,2024:.066},
        "sothebys_real_5a":  .415, "vacuous_days": 90, "desconto_medio": .044,
        "preco_m2_ref": 18800, "aluguel_yield_m": .0045,
        "adjacentes": ["Consolação","Pacaembu","Perdizes"],
        "volatilidade_hist": .024, "estoque_ref": 1050,
    },
    "Ibirapuera": {
        "historico_anual":   {2019:.056,2020:.031,2021:.101,2022:.086,2023:.071,2024:.065},
        "sothebys_real_5a":  .410, "vacuous_days": 88, "desconto_medio": .045,
        "preco_m2_ref": 18500, "aluguel_yield_m": .0046,
        "adjacentes": ["Paraíso","Vila Mariana","Moema"],
        "volatilidade_hist": .025, "estoque_ref": 1200,
    },
    "Jardim América": {
        "historico_anual":   {2019:.063,2020:.039,2021:.115,2022:.097,2023:.080,2024:.074},
        "sothebys_real_5a":  .458, "vacuous_days": 100, "desconto_medio": .036,
        "preco_m2_ref": 24500, "aluguel_yield_m": .0041,
        "adjacentes": ["Jardins","Jardim Europa","Jardim Guedala"],
        "volatilidade_hist": .021, "estoque_ref": 600,
    },
    "Jardim Guedala": {
        "historico_anual":   {2019:.058,2020:.033,2021:.105,2022:.089,2023:.073,2024:.067},
        "sothebys_real_5a":  .418, "vacuous_days": 95, "desconto_medio": .043,
        "preco_m2_ref": 19800, "aluguel_yield_m": .0044,
        "adjacentes": ["Cidade Jardim","Jardim América","Morumbi"],
        "volatilidade_hist": .023, "estoque_ref": 680,
    },
    "Pacaembu": {
        "historico_anual":   {2019:.054,2020:.030,2021:.098,2022:.083,2023:.068,2024:.063},
        "sothebys_real_5a":  .400, "vacuous_days": 92, "desconto_medio": .047,
        "preco_m2_ref": 17200, "aluguel_yield_m": .0047,
        "adjacentes": ["Higienópolis","Perdizes","Sumarezinho"],
        "volatilidade_hist": .025, "estoque_ref": 750,
    },
    "Paraíso": {
        "historico_anual":   {2019:.051,2020:.027,2021:.093,2022:.079,2023:.065,2024:.060},
        "sothebys_real_5a":  .385, "vacuous_days": 79, "desconto_medio": .051,
        "preco_m2_ref": 16000, "aluguel_yield_m": .0051,
        "adjacentes": ["Bela Vista","Vila Mariana","Ibirapuera"],
        "volatilidade_hist": .028, "estoque_ref": 1700,
    },
    "Perdizes": {
        "historico_anual":   {2019:.053,2020:.029,2021:.096,2022:.081,2023:.067,2024:.062},
        "sothebys_real_5a":  .395, "vacuous_days": 82, "desconto_medio": .049,
        "preco_m2_ref": 16900, "aluguel_yield_m": .0048,
        "adjacentes": ["Higienópolis","Pacaembu","Sumarezinho"],
        "volatilidade_hist": .026, "estoque_ref": 1600,
    },
    "Pinheiros": {
        "historico_anual":   {2019:.059,2020:.035,2021:.107,2022:.091,2023:.075,2024:.069},
        "sothebys_real_5a":  .425, "vacuous_days": 72, "desconto_medio": .044,
        "preco_m2_ref": 19500, "aluguel_yield_m": .0049,
        "adjacentes": ["Alto de Pinheiros","Vila Madalena","Jardins"],
        "volatilidade_hist": .024, "estoque_ref": 2100,
    },
    "Sumarezinho": {
        "historico_anual":   {2019:.049,2020:.025,2021:.090,2022:.076,2023:.062,2024:.057},
        "sothebys_real_5a":  .370, "vacuous_days": 85, "desconto_medio": .054,
        "preco_m2_ref": 14200, "aluguel_yield_m": .0053,
        "adjacentes": ["Perdizes","Pacaembu","Pinheiros"],
        "volatilidade_hist": .030, "estoque_ref": 1200,
    },
    "Vila Leopoldina": {
        "historico_anual":   {2019:.050,2020:.026,2021:.092,2022:.077,2023:.063,2024:.058},
        "sothebys_real_5a":  .375, "vacuous_days": 80, "desconto_medio": .052,
        "preco_m2_ref": 14800, "aluguel_yield_m": .0052,
        "adjacentes": ["Alto da Lapa","Barra Funda","Alto de Pinheiros"],
        "volatilidade_hist": .029, "estoque_ref": 900,
    },
    "Vila Mariana": {
        "historico_anual":   {2019:.052,2020:.028,2021:.095,2022:.080,2023:.066,2024:.061},
        "sothebys_real_5a":  .392, "vacuous_days": 78, "desconto_medio": .050,
        "preco_m2_ref": 16400, "aluguel_yield_m": .0050,
        "adjacentes": ["Paraíso","Ibirapuera","Brooklin"],
        "volatilidade_hist": .027, "estoque_ref": 2400,
    },
}

# Slugs ZAP para os bairros
ZAP_SLUGS = {
    "Itaim Bibi":           "sp+sao-paulo+zona-sul+itaim-bibi",
    "Vila Nova Conceição":   "sp+sao-paulo+zona-sul+vila-nova-conceicao",
    "Jardins":               "sp+sao-paulo+jardins",
    "Vila Olímpia":          "sp+sao-paulo+zona-sul+vila-olimpia",
    "Cidade Jardim":         "sp+sao-paulo+zona-oeste+cidade-jardim",
    "Jardim Europa":         "sp+sao-paulo+jardim-europa",
    "Campo Belo":            "sp+sao-paulo+zona-sul+campo-belo",
    "Alphaville":            "sp+barueri+alphaville",
    "Alto da Lapa":          "sp+sao-paulo+zona-oeste+alto-da-lapa",
    "Alto de Pinheiros":     "sp+sao-paulo+zona-oeste+alto-de-pinheiros",
    "Barra Funda":           "sp+sao-paulo+barra-funda",
    "Bela Vista":            "sp+sao-paulo+bela-vista",
    "Brooklin":              "sp+sao-paulo+zona-sul+brooklin",
    "Chácara Santo Antonio": "sp+sao-paulo+zona-sul+chacara-santo-antonio",
    "Consolação":            "sp+sao-paulo+consolacao",
    "Higienópolis":          "sp+sao-paulo+higienopolis",
    "Ibirapuera":            "sp+sao-paulo+zona-sul+ibirapuera",
    "Jardim América":        "sp+sao-paulo+jardim-america",
    "Jardim Guedala":        "sp+sao-paulo+zona-sul+jardim-guedala",
    "Pacaembu":              "sp+sao-paulo+pacaembu",
    "Paraíso":               "sp+sao-paulo+paraiso",
    "Perdizes":              "sp+sao-paulo+perdizes",
    "Pinheiros":             "sp+sao-paulo+pinheiros",
    "Sumarezinho":           "sp+sao-paulo+sumarezinho",
    "Vila Leopoldina":       "sp+sao-paulo+zona-oeste+vila-leopoldina",
    "Vila Mariana":          "sp+sao-paulo+zona-sul+vila-mariana",
}

# ─────────────────────────────────────────────────────────────────────────────
# SCRAPING FIPEZAP
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=86400)
def fetch_fipezap_indices() -> dict:
    resultado = {}
    try:
        resp = requests.get(
            "https://fipezap.zapimoveis.com.br/indicadores/",
            headers={"User-Agent": "Mozilla/5.0", "Accept-Language": "pt-BR,pt;q=0.9"},
            timeout=12,
        )
        soup = BeautifulSoup(resp.text, "html.parser")
        for bairro in DADOS_HISTORICOS:
            elem = soup.find(text=re.compile(re.escape(bairro), re.IGNORECASE))
            if elem:
                parent = elem.find_parent()
                pcts = re.findall(r"([+-]?\d+[,\.]\d+)\s*%", parent.get_text() if parent else "")
                if pcts:
                    resultado[bairro] = float(pcts[0].replace(",", ".")) / 100
    except Exception:
        pass
    for bairro, d in DADOS_HISTORICOS.items():
        if bairro not in resultado:
            anos = sorted(d["historico_anual"].keys())[-3:]
            resultado[bairro] = float(np.mean([d["historico_anual"][a] for a in anos]))
    return resultado


@st.cache_data(ttl=86400)
def calcular_todos_cenarios(fipezap_indices: dict) -> dict:
    """Calcula cenários para todos os bairros uma única vez por dia — cached."""
    return {b: calcular_taxas_cenarios(b, fipezap_indices) for b in DADOS_HISTORICOS}


# ─────────────────────────────────────────────────────────────────────────────
# TAXAS DE VALORIZAÇÃO — derivadas estatisticamente
# ─────────────────────────────────────────────────────────────────────────────
def calcular_taxas_cenarios(bairro: str, fipezap: dict) -> dict:
    d    = DADOS_HISTORICOS[bairro]
    hist = d["historico_anual"]
    anos = sorted(hist.keys())
    pesos = np.array([1.0, 1.2, 1.5, 1.8, 2.2, 2.8][: len(anos)])
    pesos /= pesos.sum()
    th    = np.array([hist[a] for a in anos])
    media = float(np.dot(pesos, th))
    std   = d["volatilidade_hist"]
    fp    = fipezap.get(bairro, media)
    ancora = 0.6 * media + 0.4 * fp
    tc = max(INFLACAO_ANUAL + 0.005, ancora - 1.5 * std)
    tr = ancora
    ganho = d["sothebys_real_5a"]
    ts    = ((1 + ganho) * (1 + INFLACAO_ANUAL) ** 5) ** (1 / 5) - 1
    to    = min(0.20, max(ancora + 1.2 * std, ts))
    tc    = min(tc, tr - 0.01)
    to    = max(to, tr + 0.01)
    return {
        "taxa_cons": tc, "taxa_real": tr, "taxa_otim": to,
        "media_hist": media, "std_hist": std, "fipezap_recente": fp,
        "historico_anual": hist, "anos_hist": anos, "taxas_hist": th.tolist(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# SCRAPING ZAP — API JSON interna
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def fetch_zap_properties(bairro_nome, quartos_min=0, vagas_min=0,
                          banheiros_min=0, area_min=0, cobertura=False) -> dict:
    slug = ZAP_SLUGS.get(bairro_nome)
    if not slug:
        return _simular_dados(bairro_nome)
    params = {
        "addressNeighborhood": bairro_nome, "addressState": "SP",
        "addressCity": "São Paulo", "listingType": "USED",
        "businessType": "SALE", "categoryPage": "RESULT",
        "size": 100, "from": 0, "unitTypes[]": "UnitType_APARTMENT",
    }
    if quartos_min   > 0: params["minBedrooms"]     = quartos_min
    if vagas_min     > 0: params["minParkingSpaces"] = vagas_min
    if banheiros_min > 0: params["minBathrooms"]     = banheiros_min
    if area_min      > 0: params["minArea"]          = area_min
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "pt-BR,pt;q=0.9",
        "Referer": "https://www.zapimoveis.com.br/",
        "x-domain": "www.zapimoveis.com.br",
    }
    try:
        resp = requests.Session().get(
            "https://glue-api.zapimoveis.com.br/v2/listings",
            headers=headers, params=params, timeout=20,
        )
        resp.raise_for_status()
        data     = resp.json()
        listings = data.get("search", {}).get("result", {}).get("listings", [])
        total    = data.get("search", {}).get("totalCount", len(listings)) or len(listings)
        props    = []
        for item in listings:
            lst     = item.get("listing", {})
            prices  = lst.get("prices", {})
            address = lst.get("address", {})
            preco = None
            for campo in ["price", "sellingPrice"]:
                v = prices.get(campo)
                if v and int(v) > 100_000:
                    preco = int(v); break
            if not preco:
                continue
            area = None
            for campo in ["usableAreas", "totalAreas"]:
                lv = lst.get(campo, [])
                if lv and int(lv[0]) > 0:
                    area = int(lv[0]); break
            q  = lst.get("bedrooms",      [None])[0]
            su = lst.get("suites",        [None])[0]
            ba = lst.get("bathrooms",     [None])[0]
            vg = lst.get("parkingSpaces", [None])[0]
            an = lst.get("floors",        [None])[0]
            subtypes = lst.get("unitSubTypes", [])
            tipo     = "Cobertura" if any("PENTHOUSE" in s.upper() for s in subtypes) else "Padrão"
            lid      = lst.get("id", "")
            link     = f"https://www.zapimoveis.com.br/imovel/{lid}/" if lid else ""
            props.append({
                "preco": preco, "area": area,
                "quartos":   int(q)  if q  is not None else None,
                "suites":    int(su) if su is not None else None,
                "banheiros": int(ba) if ba is not None else None,
                "vagas":     int(vg) if vg is not None else None,
                "andar":     int(an) if an is not None else None,
                "tipo": tipo, "bairro": address.get("neighborhood", bairro_nome),
                "link": link,
            })
        if not props:
            return _simular_dados(bairro_nome)
        return {"properties": props, "total_count": total, "status": "Live"}
    except Exception:
        return _simular_dados(bairro_nome)


def _simular_dados(bairro_nome: str) -> dict:
    rng = np.random.default_rng(
        int(hashlib.md5(f"{bairro_nome}_{date.today()}".encode()).hexdigest()[:8], 16))
    d = DADOS_HISTORICOS.get(bairro_nome, {})
    preco_m2_base = d.get("preco_m2_ref", 18000)
    estoque_ref   = d.get("estoque_ref",  1200)
    total = int(rng.uniform(estoque_ref * 0.8, estoque_ref * 1.2))
    props = []
    for _ in range(100):
        area      = max(50, int(rng.normal(160, 70)))
        quartos   = min(5, max(1, int(area / 40)))
        suites    = max(0, quartos - 1)
        banheiros = quartos + 1
        vagas     = quartos
        tipo      = "Cobertura" if rng.random() < 0.10 else "Padrão"
        andar     = int(rng.integers(1, 35))
        preco     = int(area * preco_m2_base * (0.82 + 0.36 * rng.random()))
        if tipo == "Cobertura":
            preco = int(preco * 1.38)
        props.append({
            "preco": preco, "area": area, "quartos": quartos, "suites": suites,
            "banheiros": banheiros, "vagas": vagas, "andar": andar,
            "tipo": tipo, "bairro": bairro_nome, "link": "",
        })
    return {"properties": props, "total_count": total, "status": "Simulado"}


# ─────────────────────────────────────────────────────────────────────────────
# MÉTRICAS DE MERCADO
# Usa P75+ de preço para definir "perfil MBRAS" e estima o estoque real no perfil
# ─────────────────────────────────────────────────────────────────────────────
def calcular_metricas(properties: list, total_estoque: int, filtros: dict) -> dict:
    if not properties:
        return _metricas_vazias(total_estoque)

    df   = pd.DataFrame(properties)
    mask = pd.Series([True] * len(df))
    if filtros.get("quartos_min",   0) > 0: mask &= df["quartos"].fillna(0)   >= filtros["quartos_min"]
    if filtros.get("vagas_min",     0) > 0: mask &= df["vagas"].fillna(0)     >= filtros["vagas_min"]
    if filtros.get("banheiros_min", 0) > 0: mask &= df["banheiros"].fillna(0) >= filtros["banheiros_min"]
    if filtros.get("area_min",      0) > 0: mask &= df["area"].fillna(0)      >= filtros["area_min"]
    if filtros.get("cobertura",  False):    mask &= df["tipo"] == "Cobertura"

    df_f = df[mask].copy() if mask.any() else df.copy()

    # Perfil MBRAS: acima do P75 de preço (3º quartil para cima)
    precos_todos = df_f["preco"].dropna()
    if len(precos_todos) >= 4:
        p75 = precos_todos.quantile(0.75)
        df_mbras = df_f[df_f["preco"] >= p75].copy()
    else:
        df_mbras = df_f.copy()
        p75 = 0

    # Estimar imóveis no perfil MBRAS no estoque total
    # ratio da amostra filtrada / amostra total × estoque real
    ratio_amostra = len(df_mbras) / max(len(df), 1)
    imoveis_perfil_estimado = max(int(ratio_amostra * total_estoque), len(df_mbras))

    precos = df_mbras["preco"].dropna()
    areas  = df_mbras["area"].dropna()

    # Vetorizado — evita iterrows lento
    mask_m2 = df_mbras["area"].notna() & (df_mbras["area"] > 0) & df_mbras["preco"].notna()
    preco_m2_series = (df_mbras.loc[mask_m2, "preco"] / df_mbras.loc[mask_m2, "area"])
    preco_m2 = preco_m2_series.tolist()

    # Stats do estoque total (sem filtro P75) para KPIs "todos os imóveis"
    precos_total = df_f["preco"].dropna()
    mask_m2_tot  = df_f["area"].notna() & (df_f["area"] > 0) & df_f["preco"].notna()
    pm2_total    = (df_f.loc[mask_m2_tot, "preco"] / df_f.loc[mask_m2_tot, "area"]).tolist()

    return {
        "total_imoveis":         total_estoque,
        "imoveis_perfil":        imoveis_perfil_estimado,
        "p75_corte":             int(p75) if p75 else 0,
        # Todos os imóveis anunciados (sem corte P75)
        "preco_medio_total":     int(precos_total.mean())        if len(precos_total) else 0,
        "preco_mediana_total":   int(precos_total.median())      if len(precos_total) else 0,
        "std_dev_total":         int(precos_total.std())         if len(precos_total) > 1 else 0,
        "preco_m2_medio_total":  int(np.mean(pm2_total))        if pm2_total else 0,
        "preco_m2_med_total":    int(np.median(pm2_total))      if pm2_total else 0,
        # P75+ (perfil MBRAS)
        "preco_medio":           int(precos.mean())              if len(precos) else 0,
        "preco_mediana":         int(precos.median())            if len(precos) else 0,
        "preco_m2_medio":        int(np.mean(preco_m2))         if preco_m2 else 0,
        "preco_m2_mediana":      int(np.median(preco_m2))       if preco_m2 else 0,
        "area_media":            int(areas.mean())               if len(areas) else 0,
        "std_dev":               int(precos.std())               if len(precos) > 1 else 0,
        "cobertura_pct":         round(100*(df_mbras["tipo"]=="Cobertura").sum()/max(len(df_mbras),1), 1),
        "vagas_media":           round(df_mbras["vagas"].dropna().mean(), 1) if "vagas" in df_mbras.columns else 0,
        "precos":                precos.tolist(),
        "df_filtrado":           df_mbras,
        "heat_index":            50,
    }


def _metricas_vazias(n):
    return {
        "total_imoveis": n, "imoveis_perfil": 0, "p75_corte": 0,
        "preco_medio_total": 0, "preco_mediana_total": 0, "std_dev_total": 0,
        "preco_m2_medio_total": 0, "preco_m2_med_total": 0,
        "preco_medio": 0, "preco_mediana": 0, "preco_m2_medio": 0,
        "preco_m2_mediana": 0, "area_media": 0, "std_dev": 0,
        "cobertura_pct": 0, "vagas_media": 0,
        "precos": [], "df_filtrado": pd.DataFrame(), "heat_index": 50,
    }


# ─────────────────────────────────────────────────────────────────────────────
# HEAT INDEX — 4 componentes, usa retorno total no custo de oportunidade
# ─────────────────────────────────────────────────────────────────────────────
def calcular_heat_index(bairro, total_imoveis, imoveis_perfil, taxa_real, para_locacao) -> dict:
    d = DADOS_HISTORICOS[bairro]
    yield_m       = d["aluguel_yield_m"]
    yield_liq_aa  = yield_m * 12 * 0.85
    retorno_total = taxa_real + (yield_liq_aa if para_locacao else 0)
    cdi_liq       = CDI_ANUAL * 0.85
    alpha         = retorno_total - cdi_liq

    # 1. Escassez de estoque (0–30)
    # Imóveis de ultra-alto padrão são sempre escassos — base mínima de 15 pts.
    # Fórmula: quanto menor a fatia do perfil MBRAS no estoque total, mais escasso.
    # Range: 0.5% = 25 pts; 5%+ = 15 pts (segmento premium nunca "frio")
    if total_imoveis > 0:
        pct_perfil = imoveis_perfil / total_imoveis  # ex: 0.01 = 1%
        # Score cresce conforme escassez — normalizado entre 0.5% (max) e 5% (min)
        s_esc = float(np.clip(15 + 15 * (1 - min(pct_perfil / 0.05, 1.0)), 15, 30))
    else:
        s_esc = 22.0

    # 2. Custo de oportunidade vs CDI líquido (0–25)
    # Compara o retorno total do imóvel com o CDI líquido de IR (benchmark de renda fixa).
    # Alpha de 0% = 12 pts (neutro); +5% = 25 pts; -3% = 0 pts
    s_op = float(np.clip(12 + 13 * (alpha / 0.05), 0, 25))

    # 3. R$/m² vs bairros adjacentes (0–25)
    # Bairro que sustenta preço premium vs. vizinhos tem demanda estrutural forte.
    # Paridade com adjacentes = 15 pts; +30% acima = 25 pts; -20% abaixo = 5 pts
    adj = [DADOS_HISTORICOS[b]["preco_m2_ref"] for b in d["adjacentes"] if b in DADOS_HISTORICOS]
    if adj:
        ratio_adj = (d["preco_m2_ref"] / np.mean(adj)) - 1  # ex: +0.15 = 15% acima
        s_adj = float(np.clip(15 + 10 * (ratio_adj / 0.30), 5, 25))
    else:
        s_adj = 15.0

    # 4. Momentum histórico (0–20)
    # Mede se o bairro está acelerando ou desacelerando vs. anos anteriores.
    # Valorização estável >6% = 12 pts base; acelerando = até 20; desacelerando = até 6
    hist   = d["historico_anual"]
    anos3  = sorted(hist.keys())[-3:]
    tx3    = [hist[a] for a in anos3]
    media3 = float(np.mean(tx3))
    if len(tx3) >= 2:
        delta = tx3[-1] - tx3[0]   # aceleração nos últimos 3 anos
        # Base: nível absoluto de valorização (>7% = bom)
        base_score  = float(np.clip(10 * (media3 / 0.07), 6, 14))
        delta_score = float(np.clip(6 * (delta / 0.02), -4, 6))
        s_mom = float(np.clip(base_score + delta_score, 6, 20))
    else:
        s_mom = 12.0

    heat_raw   = s_esc + s_op + s_adj + s_mom
    heat_total = int(np.clip(heat_raw, 0, 100))

    return {
        "heat_total":     heat_total,
        "escassez_score": round(s_esc, 1),
        "oport_score":    round(s_op,  1),
        "adj_score":      round(s_adj, 1),
        "momentum_score": round(s_mom, 1),
        "retorno_total":  retorno_total * 100,
        "yield_liq":      yield_liq_aa * 100,
        "alpha":          alpha * 100,
        "cdi_liquido":    cdi_liq * 100,
    }


# ─────────────────────────────────────────────────────────────────────────────
# PROJEÇÃO
# ─────────────────────────────────────────────────────────────────────────────
def projetar_valorizacao(preco, bairro, anos, cenarios, para_locacao) -> dict:
    tc, tr, to = cenarios["taxa_cons"], cenarios["taxa_real"], cenarios["taxa_otim"]
    d     = DADOS_HISTORICOS[bairro]
    ym    = d["aluguel_yield_m"]
    yield_aa = ym * 12 * 0.85 if para_locacao else 0

    # Taxa efetiva total = valorização + yield
    tc_ef = tc + yield_aa
    tr_ef = tr + yield_aa
    to_ef = to + yield_aa

    serie = list(range(date.today().year, date.today().year + anos + 1))
    n     = len(serie)
    proj_cons = [preco * ((1 + tc_ef) ** i) for i in range(n)]
    proj_real = [preco * ((1 + tr_ef) ** i) for i in range(n)]
    proj_otim = [preco * ((1 + to_ef) ** i) for i in range(n)]
    proj_infl = [preco * ((1 + INFLACAO_ANUAL) ** i) for i in range(n)]
    proj_cdi  = [preco * ((1 + CDI_ANUAL * 0.85) ** i) for i in range(n)]

    return {
        "anos": serie,
        "taxa_cons": tc_ef * 100, "taxa_real": tr_ef * 100, "taxa_otim": to_ef * 100,
        "taxa_val_pura": tr * 100,
        "proj_cons": proj_cons, "proj_real": proj_real, "proj_otim": proj_otim,
        "proj_infl": proj_infl, "proj_cdi": proj_cdi,
        "valor_final": proj_real[-1],
        "ganho_acum":  ((proj_real[-1] / preco) - 1) * 100,
        "alpha_anual": (tr_ef - INFLACAO_ANUAL) * 100,
        "alpha_acum":  (((1 + tr_ef) ** anos / (1 + INFLACAO_ANUAL) ** anos) - 1) * 100,
        "yield_aa":    yield_aa * 100,
    }


# ─────────────────────────────────────────────────────────────────────────────
# MÉTRICAS DO INVESTIDOR
# ─────────────────────────────────────────────────────────────────────────────
def calcular_metricas_investidor(preco, bairro, horizonte, taxa_real, area=200.0, para_locacao=False) -> dict:
    d              = DADOS_HISTORICOS[bairro]
    ym             = d["aluguel_yield_m"]
    alug_mensal    = preco * ym
    alug_anual     = alug_mensal * 12
    custo_cond     = area * 38
    iptu           = preco * 0.0015
    manut          = preco * 0.005
    custo_anual    = (custo_cond * 12) + iptu + manut
    noi            = alug_anual - custo_anual
    cap_rate       = noi / preco if preco > 0 else 0
    payback        = preco / max(noi, 1)

    yield_liq_aa   = ym * 12 * 0.85
    retorno_total  = taxa_real + (yield_liq_aa if para_locacao else 0)

    # TIR com aluguel
    fluxos = [-(preco * 1.04)]
    for i in range(1, horizonte + 1):
        f = noi * ((1 + INFLACAO_ANUAL) ** i)
        if i == horizonte:
            f += preco * ((1 + taxa_real) ** i) * 0.94
        fluxos.append(f)
    try:
        tir = float(npf.irr(fluxos))
    except Exception:
        tir = taxa_real + cap_rate - 0.005

    # Patrimônio total ano a ano (principal + aluguel acumulado)
    pat_serie = []
    alug_acum = 0.0
    for i in range(1, horizonte + 1):
        val_p      = preco * ((1 + taxa_real) ** i)
        alug_acum += noi * ((1 + INFLACAO_ANUAL) ** i)
        pat_serie.append(val_p + (alug_acum if para_locacao else 0))

    val_imovel_total = pat_serie[-1] if pat_serie else preco * ((1 + taxa_real) ** horizonte)
    val_s_alug       = preco * ((1 + taxa_real) ** horizonte)

    val = {
        "imovel":          val_imovel_total,
        "imovel_s_aluguel":val_s_alug,
        "cdi":             preco * ((1 + CDI_ANUAL * 0.85) ** horizonte),
        "selic":           preco * ((1 + SELIC_ANUAL * 0.85) ** horizonte),
        "igpm":            preco * ((1 + IGPM_ANUAL) ** horizonte),
        "ibov":            preco * ((1 + IBOV_ANUAL_HIST) ** horizonte),
        "ifix":            preco * ((1 + IFIX_ANUAL) ** horizonte),
        "imob":            preco * ((1 + IMOB_ANUAL) ** horizonte),
        "usd":             preco * ((1 + USD_APRECIACAO) ** horizonte),
        "inflacao":        preco * ((1 + INFLACAO_ANUAL) ** horizonte),
    }

    # Simulação comprar vs alugar — vetorizado com cumsum
    alug_mkt_anual = alug_mensal * 12
    cdi_liq_dec    = CDI_ANUAL * 0.85
    anos_v         = np.arange(1, horizonte + 1)
    # Comprar: principal valorizado + NOI acumulado (reajustado por IPCA)
    noi_anual_v    = noi * (1 + INFLACAO_ANUAL) ** anos_v
    noi_acum_v     = np.cumsum(noi_anual_v)
    val_principal_v = preco * (1 + taxa_real) ** anos_v
    serie_comprar  = ((val_principal_v + (noi_acum_v if para_locacao else 0)) / 1e6).tolist()
    # Alugar+CDI: capital cresce no CDI, desconta aluguel pago reajustado por IGPM
    cdi_v          = preco * (1 + cdi_liq_dec) ** anos_v
    alug_pago_v    = alug_mkt_anual * (1 + IGPM_ANUAL) ** anos_v
    alug_pago_acum = np.cumsum(alug_pago_v)
    serie_alugar   = np.maximum(0, (cdi_v - alug_pago_acum) / 1e6).tolist()

    return {
        "aluguel_mensal":    alug_mensal,
        "aluguel_anual":     alug_anual,
        "custo_anual":       custo_anual,
        "noi":               noi,
        "cap_rate":          cap_rate * 100,
        "payback_anos":      payback,
        "tir":               tir * 100,
        "retorno_total_aa":  retorno_total * 100,
        "yield_liq_aa":      yield_liq_aa * 100,
        "alpha_acum":        ((val_imovel_total / val["inflacao"]) - 1) * 100,
        "custo_nao_comprar": val_imovel_total - val["cdi"],
        "vacuous_days":      d["vacuous_days"],
        "desconto_liquidez": d["desconto_medio"] * 100,
        "pat_serie":         pat_serie,
        "serie_comprar":     serie_comprar,
        "serie_alugar":      serie_alugar,
        "val":               val,
        "fluxos":            fluxos,
    }


# ─────────────────────────────────────────────────────────────────────────────
# INTELIGÊNCIA DE MERCADO — prompt aprimorado
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=1800)
def get_mbras_intelligence(bairro: str) -> list:
    """Busca notícias e classifica em paralelo via ThreadPoolExecutor."""
    query = (
        f'("{bairro}" OR "imóveis {bairro}" OR "apartamentos {bairro}") '
        f'AND (valorização OR lançamento OR infraestrutura OR incorporadora OR '
        f'"mercado imobiliário" OR investimento OR "alto padrão" OR luxo OR incorporação)'
    )
    url = (
        f"https://newsapi.org/v2/everything?q={query}"
        f"&sortBy=publishedAt&language=pt&apiKey={NEWS_API_KEY}&pageSize=15"
    )

    def classificar_artigo(art):
        prompt = (
            f"Analista imobiliário de luxo. Avalie o impacto desta notícia para imóveis "
            f"de alto padrão (acima de R$5M) no bairro {bairro}, São Paulo.\n"
            f"Relevante se: menciona {bairro} diretamente, trata de lançamentos/valorização/"
            f"infraestrutura/crédito imobiliário/incorporadoras do bairro.\n"
            f"Irrelevante: política geral, crimes, esportes, cultura sem relação imobiliária.\n"
            f'Responda APENAS JSON: {{"relevante":"S/N","sentimento":"OTIMISTA/PESSIMISTA/NEUTRO",'
            f'"insight":"impacto em {bairro} em até 12 palavras","confianca":"ALTA/MEDIA/BAIXA"}}\n'
            f"Notícia: {art.get('title','')} — {art.get('description','')}"
        )
        try:
            res  = client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model="llama-3.1-8b-instant",
                response_format={"type": "json_object"},
                temperature=0.05,
                max_tokens=120,
            )
            data = json.loads(res.choices[0].message.content)
            if data.get("relevante") == "S" and data.get("confianca") in ("ALTA", "MEDIA"):
                art["ia_report"] = data
                return art
        except Exception:
            pass
        return None

    resultado = []
    try:
        arts = requests.get(url, timeout=10).json().get("articles", [])[:12]
        with ThreadPoolExecutor(max_workers=6) as executor:
            futures = {executor.submit(classificar_artigo, art): art for art in arts}
            for future in as_completed(futures, timeout=20):
                r = future.result()
                if r is not None:
                    resultado.append(r)
    except Exception:
        pass
    return resultado


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
st.sidebar.title("⚙️ Configurações MBRAS")

bairros_lista = sorted(DADOS_HISTORICOS.keys())
bairro = st.sidebar.selectbox("Localização Premium", bairros_lista)

st.sidebar.markdown("### Perfil do Imóvel")
quartos_min   = st.sidebar.selectbox("Quartos mínimo",   [0,1,2,3,4,5], format_func=lambda x: "Qualquer" if x==0 else f"{x}+")
vagas_min     = st.sidebar.selectbox("Vagas mínimo",     [0,1,2,3,4],   format_func=lambda x: "Qualquer" if x==0 else f"{x}+")
banheiros_min = st.sidebar.selectbox("Banheiros mínimo", [0,1,2,3,4,5], format_func=lambda x: "Qualquer" if x==0 else f"{x}+")
area_min      = st.sidebar.number_input("Área mínima (m²)", 0, 1000, 0, 10)
cobertura     = st.sidebar.checkbox("Somente coberturas")

st.sidebar.markdown("### Parâmetros Financeiros")
valor_imovel = st.sidebar.number_input(
    "Valor do imóvel (R$)", 500_000, 200_000_000, 12_000_000, 500_000, format="%d")
area_imovel  = st.sidebar.number_input("Área do imóvel (m²)", 50, 3000, 300, 10)
horizonte    = st.sidebar.slider("Horizonte de projeção (anos)", 1, 20, 5)

st.sidebar.markdown("### Modo de Análise")
para_locacao = st.sidebar.checkbox(
    "🏠 Comprar para locação",
    value=False,
    help=(
        "Ativa a lógica de retorno total (valorização + renda de aluguel). "
        "Todas as métricas, gráficos e projeções passam a considerar o yield "
        "de aluguel líquido de IR e custos operacionais."
    ),
)
if para_locacao:
    ym_bairro = DADOS_HISTORICOS[bairro]["aluguel_yield_m"]
    st.sidebar.info(
        f"Yield de aluguel estimado: **{ym_bairro*12*100:.1f}% a.a.** bruto "
        f"({ym_bairro*12*0.85*100:.1f}% líq. IR)"
    )

filtros = {
    "quartos_min": quartos_min, "vagas_min": vagas_min,
    "banheiros_min": banheiros_min, "area_min": area_min, "cobertura": cobertura,
}

# ─────────────────────────────────────────────────────────────────────────────
# CARREGAMENTO
# ─────────────────────────────────────────────────────────────────────────────
with st.spinner("Carregando inteligência de mercado…"):
    fipezap        = fetch_fipezap_indices()
    cenarios       = calcular_taxas_cenarios(bairro, fipezap)
    todos_cenarios = calcular_todos_cenarios(fipezap)   # cached — não recalcula toda vez
    dados_zap      = fetch_zap_properties(bairro, quartos_min, vagas_min, banheiros_min, area_min, cobertura)
    metricas       = calcular_metricas(dados_zap["properties"], dados_zap["total_count"], filtros)
    projecao       = projetar_valorizacao(valor_imovel, bairro, horizonte, cenarios, para_locacao)
    inv            = calcular_metricas_investidor(
        valor_imovel, bairro, horizonte, cenarios["taxa_real"], float(area_imovel), para_locacao)
    heat_data      = calcular_heat_index(
        bairro, metricas["total_imoveis"], metricas["imoveis_perfil"],
        cenarios["taxa_real"], para_locacao)
    metricas["heat_index"] = heat_data["heat_total"]

# Notícias carregadas separadamente — não bloqueiam o render inicial
with st.spinner("Buscando inteligência de mercado…"):
    noticias = get_mbras_intelligence(bairro)

cdi_liq_pct = CDI_ANUAL * 0.85 * 100

# ─────────────────────────────────────────────────────────────────────────────
# BANNER — modo ativo
# ─────────────────────────────────────────────────────────────────────────────
if para_locacao:
    st.info(
        f"🏠 **Modo Comprar para Locação ativo** — todas as métricas incluem "
        f"valorização + yield de aluguel líquido ({DADOS_HISTORICOS[bairro]['aluguel_yield_m']*12*0.85*100:.1f}% a.a.)."
    )

# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
t1, t2, t3, t4, t5 = st.tabs([
    "💰 Valorização & Alpha",
    "📊 Mercado & Comparáveis",
    "🏦 Métricas do Investidor",
    "📈 Projeções Detalhadas",
    "🔍 Inteligência de Mercado",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1
# ══════════════════════════════════════════════════════════════════════════════
with t1:
    label_taxa = "Retorno Total" if para_locacao else "Taxa Realista"
    st.title(f"Valorização Projetada — {bairro}")
    st.caption(
        f"FipeZAP recente: {cenarios['fipezap_recente']*100:.1f}% a.a. | "
        f"Volatilidade histórica: ±{cenarios['std_hist']*100:.1f}% | "
        f"{'Modo: valorização + aluguel' if para_locacao else 'Modo: só valorização'}"
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Valor do Ativo", f"R$ {valor_imovel/1e6:.2f}M")
    col2.metric(f"{label_taxa} (a.a.)", f"{projecao['taxa_real']:.1f}%",
                help=f"Valorização: {projecao['taxa_val_pura']:.1f}%"
                     + (f" + Yield líq.: {projecao['yield_aa']:.1f}%" if para_locacao else ""))
    col3.metric("Alpha vs. IPCA (a.a.)", f"+{projecao['alpha_anual']:.1f}%")
    col4.metric(f"Valor em {projecao['anos'][-1]}", f"R$ {projecao['valor_final']/1e6:.2f}M",
                delta=f"+{projecao['ganho_acum']:.1f}%")

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(projecao["anos"], [v/1e6 for v in projecao["proj_real"]],
            color="#B8860B", lw=4, label=f"{label_taxa} realista — {projecao['taxa_real']:.1f}% a.a.")
    ax.plot(projecao["anos"], [v/1e6 for v in projecao["proj_cons"]],
            color="#6c757d", lw=2, ls="--", label=f"Conservador — {projecao['taxa_cons']:.1f}% a.a.")
    ax.plot(projecao["anos"], [v/1e6 for v in projecao["proj_otim"]],
            color="#28a745", lw=2, ls="-.", label=f"Otimista — {projecao['taxa_otim']:.1f}% a.a.")
    ax.plot(projecao["anos"], [v/1e6 for v in projecao["proj_infl"]],
            color="white", lw=1.5, ls=":", alpha=0.4, label=f"IPCA — {INFLACAO_ANUAL*100:.1f}%")
    ax.plot(projecao["anos"], [v/1e6 for v in projecao["proj_cdi"]],
            color="#4a9ced", lw=1.5, ls=":", alpha=0.6, label=f"CDI líq. — {cdi_liq_pct:.1f}%")
    ax.fill_between(projecao["anos"],
                    [v/1e6 for v in projecao["proj_cons"]],
                    [v/1e6 for v in projecao["proj_otim"]],
                    alpha=0.07, color="#B8860B")
    ax.set_facecolor("#0e1117"); fig.patch.set_facecolor("#0e1117")
    ax.tick_params(colors="white"); ax.set_xlabel("Ano", color="white")
    ax.set_ylabel("Valor (R$ M)", color="white")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"R$ {x:.1f}M"))
    ax.legend(facecolor="#1e2127", labelcolor="white", fontsize=9)
    st.pyplot(fig)

    with st.expander("📅 Histórico de Valorização por Ano (FipeZAP)"):
        hist   = cenarios["historico_anual"]
        anos_h = sorted(hist.keys())
        tx_h   = [hist[a] * 100 for a in anos_h]
        fh, ah = plt.subplots(figsize=(9, 3))
        cores_h = ["#28a745" if t > INFLACAO_ANUAL*100 else "#dc3545" for t in tx_h]
        ah.bar(anos_h, tx_h, color=cores_h, alpha=0.8, width=0.6)
        ah.axhline(INFLACAO_ANUAL*100, color="white", lw=1, ls="--", alpha=0.5, label="IPCA")
        ah.axhline(cenarios["taxa_real"]*100, color="#B8860B", lw=1.5, ls="-.", label="Realista proj.")
        ah.set_facecolor("#0e1117"); fh.patch.set_facecolor("#0e1117")
        ah.tick_params(colors="white"); ah.set_ylabel("Valorização (%)", color="white")
        ah.legend(facecolor="#1e2127", labelcolor="white", fontsize=9)
        st.pyplot(fh)
        st.caption(f"Fonte: FipeZAP / SECOVI-SP 2019–2024. "
                   f"Taxa realista projetada: {cenarios['taxa_real']*100:.1f}% a.a.")

    with st.expander("🔍 Fundamentos da Projeção"):
        st.markdown(f"""
<div class='projection-card'>
<h4>Metodologia dos Cenários</h4>
<ul>
<li><b>Conservador ({projecao['taxa_cons']:.1f}% a.a.):</b> média histórica ponderada − 1,5σ.</li>
<li><b>Realista ({projecao['taxa_real']:.1f}% a.a.):</b> blend 60% histórico ponderado + 40% FipeZAP recente
  {'+' if para_locacao else ''}{' yield aluguel líq. ' + str(round(projecao['yield_aa'],1)) + '% a.a.' if para_locacao else ''}.</li>
<li><b>Otimista ({projecao['taxa_otim']:.1f}% a.a.):</b> média + 1,2σ, calibrado pelo estudo Sotheby's
  ({DADOS_HISTORICOS[bairro]['sothebys_real_5a']*100:.1f}% real em 5 anos).</li>
<li><b>Volatilidade histórica:</b> ±{cenarios['std_hist']*100:.1f}% a.a.</li>
</ul>
<p><b>Alpha anual:</b> {projecao['alpha_anual']:.1f}% | <b>Alpha acumulado ({horizonte} anos):</b> {projecao['alpha_acum']:.1f}%</p>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2
# ══════════════════════════════════════════════════════════════════════════════
with t2:
    st.subheader(f"Mercado & Comparáveis — {bairro}")
    perf = []
    if quartos_min:   perf.append(f"{quartos_min}+ quartos")
    if vagas_min:     perf.append(f"{vagas_min}+ vagas")
    if banheiros_min: perf.append(f"{banheiros_min}+ banheiros")
    if area_min:      perf.append(f"≥{area_min}m²")
    if cobertura:     perf.append("cobertura")
    st.caption(
        f"Perfil: {', '.join(perf) or 'todos'} | Segmento MBRAS: P75+ de preço | "
        f"Fonte: Zap Imóveis ({dados_zap['status']})"
    )

    # ── Heat Index ────────────────────────────────────────────────────────────
    st.markdown("### 🔥 Heat Index MBRAS")
    hi = heat_data["heat_total"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Heat Index Total", f"{hi}/100")
    c2.metric("Escassez de Estoque", f"{heat_data['escassez_score']:.0f}/30",
              help=(
                  "**O que é:** mede o quão raro é encontrar imóveis do perfil MBRAS "
                  "(alto padrão, P75+) dentro do estoque disponível neste bairro. "
                  "Quanto menor a oferta em relação à demanda, maior a pontuação — "
                  "e maior a tendência de valorização. "
                  "Bairros com poucos imóveis de alto padrão disponíveis têm score alto "
                  "porque compradores competem pelo mesmo ativo escasso."
              ))
    c3.metric("Custo de Oportunidade", f"{heat_data['oport_score']:.0f}/25",
              help=(
                  "**O que é:** compara o retorno que o imóvel oferece com o que o investidor "
                  "obteria simplesmente deixando o dinheiro no CDI. "
                  f"Neste bairro, o retorno estimado do imóvel é de {heat_data['retorno_total']:.1f}% a.a. "
                  f"{'(valorização + aluguel líquido) ' if para_locacao else '(valorização) '}"
                  f"contra {heat_data['cdi_liquido']:.1f}% a.a. do CDI líquido de IR. "
                  f"**Alpha: {heat_data['alpha']:+.1f}% a.a.** — "
                  "quanto maior esse número, mais vantajoso é comprar o imóvel em vez de aplicar em renda fixa."
              ))
    c4.metric("Comparáveis Adjacentes", f"{heat_data['adj_score']:.0f}/25",
              help=(
                  f"**O que é:** analisa se {bairro} sustenta um preço por m² "
                  f"superior aos bairros vizinhos ({', '.join(DADOS_HISTORICOS[bairro]['adjacentes'])}). "
                  "Um bairro que se mantém consistentemente mais caro que seus vizinhos demonstra "
                  "demanda estrutural — ou seja, compradores pagam o prêmio de localização mesmo "
                  "quando há alternativas próximas. "
                  "Isso é sinal de resiliência de preço em cenários adversos."
              ))
    c5.metric("Momentum Histórico", f"{heat_data['momentum_score']:.0f}/20",
              help=(
                  "**O que é:** mede a força e a tendência de valorização do bairro nos últimos anos. "
                  "Avalia tanto o nível absoluto de valorização (bairros que crescem consistentemente acima "
                  "da inflação) quanto a aceleração recente — se o bairro está ganhando ou perdendo tração. "
                  "Um score alto indica que o mercado local tem vento a favor: "
                  "novos projetos, infraestrutura, ou crescimento de demanda."
              ))

    pct = hi / 100
    st.markdown(f"""
<div style="background:#1e2127;border-radius:10px;padding:12px;margin:8px 0;">
  <div style="display:flex;justify-content:space-between;color:#aaa;font-size:12px;margin-bottom:4px;">
    <span>Frio</span><span>Equilibrado</span><span>Aquecido</span><span>Fervendo</span>
  </div>
  <div style="background:#333;border-radius:8px;height:18px;position:relative;">
    <div style="width:{pct*100:.0f}%;background:linear-gradient(to right,#1a6b3a,#b8860b,#8b0000);
         height:100%;border-radius:8px;"></div>
    <div style="position:absolute;top:0;left:{max(2,pct*100-1):.0f}%;
         width:3px;height:18px;background:white;border-radius:2px;"></div>
  </div>
</div>
""", unsafe_allow_html=True)

    if hi >= 85:   interp = "🔥 Fervendo — escassez extrema, momentum forte, alpha elevado vs. renda fixa."
    elif hi >= 70: interp = "🌡️ Muito aquecido — demanda robusta, janela de compra favorável."
    elif hi >= 55: interp = "⚡ Aquecido — mercado favorável ao comprador premium."
    elif hi >= 40: interp = "⚖️ Equilibrado — oferta e demanda ajustadas."
    else:          interp = "❄️ Esfriando — excesso de oferta, momento de negociação."
    st.info(f"**Análise:** {interp}")

    st.markdown("---")
    st.markdown("### KPIs de Mercado")

    col1, col2, col3 = st.columns(3)
    col1.metric("Estoque total (bairro)",         f"{metricas['total_imoveis']:,}")
    col2.metric("Imóveis segmento MBRAS (P75+, est.)", f"{metricas['imoveis_perfil']:,}",
                help=f"Estimativa P75+ de preço. Corte: R$ {metricas['p75_corte']/1e6:.2f}M")
    col3.metric("R$/m² referência (FipeZAP)",     f"R$ {DADOS_HISTORICOS[bairro]['preco_m2_ref']:,.0f}")

    # Preço médio — todos vs P75
    col4, col5, col6 = st.columns(3)
    col4.metric("Preço médio — todos os anúncios",
                f"R$ {metricas['preco_medio_total']/1e6:.2f}M" if metricas["preco_medio_total"] else "–",
                help="Média de todos os imóveis anunciados no bairro, sem filtro de segmento.")
    col5.metric("Preço médio — P75 (segmento MBRAS)",
                f"R$ {metricas['preco_medio']/1e6:.2f}M" if metricas["preco_medio"] else "–",
                help="Média dos imóveis acima do 3º quartil de preço — perfil de alto padrão MBRAS.")
    col6.metric("R$/m² médio — todos",
                f"R$ {metricas['preco_m2_medio_total']:,.0f}" if metricas["preco_m2_medio_total"] else "–")

    # Mediana — todos vs P75
    col7, col8, col9 = st.columns(3)
    col7.metric("Mediana — todos os anúncios",
                f"R$ {metricas['preco_mediana_total']/1e6:.2f}M" if metricas["preco_mediana_total"] else "–",
                help="50% dos imóveis anunciados custam abaixo deste valor.")
    col8.metric("Mediana — P75 (segmento MBRAS)",
                f"R$ {metricas['preco_mediana']/1e6:.2f}M" if metricas["preco_mediana"] else "–",
                help="50% dos imóveis premium (P75+) custam abaixo deste valor.")
    col9.metric("R$/m² médio — P75",
                f"R$ {metricas['preco_m2_medio']:,.0f}" if metricas["preco_m2_medio"] else "–")

    # Desvio padrão — todos vs P75
    col10, col11, col12 = st.columns(3)
    col10.metric("Desvio padrão — todos",
                 f"R$ {metricas['std_dev_total']/1e6:.2f}M" if metricas["std_dev_total"] else "–",
                 help="Dispersão de preços de todos os anúncios. Quanto maior, mais heterogêneo o mercado.")
    col11.metric("Desvio padrão — P75",
                 f"R$ {metricas['std_dev']/1e6:.2f}M" if metricas["std_dev"] else "–",
                 help="Dispersão de preços no segmento premium. Valores altos indicam oportunidades de arbitragem.")
    col12.metric("% Coberturas (P75+)",            f"{metricas['cobertura_pct']:.1f}%")

    d_b = DADOS_HISTORICOS[bairro]
    col10, col11 = st.columns(2)
    col10.metric("⏱ Tempo médio de venda", f"{d_b['vacuous_days']} dias",
                 help="Fonte: SECOVI-SP — segmento premium.")
    col11.metric("💧 Desconto de liquidez", f"{d_b['desconto_medio']*100:.1f}%",
                 help="Desconto médio em vendas rápidas ≤30 dias.")

    if metricas["preco_mediana"] > 0:
        d_med = ((valor_imovel / metricas["preco_mediana"]) - 1) * 100
        st.info(
            f"**Posicionamento:** R$ {valor_imovel/1e6:.2f}M está "
            f"**{abs(d_med):.1f}% {'acima' if d_med > 0 else 'abaixo'}** "
            f"da mediana do segmento P75+ deste bairro."
        )

    # ── Comparáveis detalhados ────────────────────────────────────────────────
    df_comp = metricas["df_filtrado"].head(20).copy()
    if not df_comp.empty:
        with st.expander("📋 Comparáveis detalhados — segmento MBRAS (P75+, até 20 imóveis)"):
            cols_exib = [c for c in
                ["preco","area","quartos","suites","banheiros","vagas","andar","tipo","link"]
                if c in df_comp.columns]
            df_exib = df_comp[cols_exib].copy()
            df_exib["preco"] = df_exib["preco"].apply(lambda x: f"R$ {x/1e6:.2f}M" if pd.notna(x) else "–")
            df_exib["area"]  = df_exib["area"].apply(lambda x: f"{x:.0f} m²" if pd.notna(x) else "–")

            # Links clicáveis — força exibição mesmo com dados simulados
            if "link" in df_exib.columns:
                def formatar_link(x):
                    if isinstance(x, str) and x.startswith("https://www.zapimoveis"):
                        return f'<a href="{x}" target="_blank" style="color:#B8860B;">🔗 Ver no ZAP</a>'
                    return '<span style="color:#666;">–</span>'
                df_exib["link"] = df_exib["link"].apply(formatar_link)
                st.write(df_exib.to_html(escape=False, index=False), unsafe_allow_html=True)
                if dados_zap["status"] == "Simulado":
                    st.caption("⚠️ Dados simulados — links não disponíveis. Ative o scraping ao vivo para ver links reais.")
            else:
                st.dataframe(df_exib, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3
# ══════════════════════════════════════════════════════════════════════════════
with t3:
    st.subheader("Inteligência Patrimonial")
    retorno_total_aa = inv["retorno_total_aa"]
    alpha_vs_cdi     = retorno_total_aa - cdi_liq_pct

    st.markdown(f"""
<div class='projection-card' style="border-left:4px solid {'#28a745' if alpha_vs_cdi>0 else '#dc3545'};">
<h4>{'Retorno Total (valorização + aluguel)' if para_locacao else 'Retorno por Valorização'}</h4>
<p style="font-size:1.5em;color:#B8860B;font-weight:bold;">
  {retorno_total_aa:.1f}% a.a. &nbsp;
  <span style="font-size:.7em;color:{'#28a745' if alpha_vs_cdi>0 else '#dc3545'};">
    ({alpha_vs_cdi:+.1f}% vs. CDI líquido de {cdi_liq_pct:.1f}% a.a.)
  </span>
</p>
<p style="color:#aaa;font-size:.9em;">
  Valorização: {cenarios['taxa_real']*100:.1f}% a.a.
  {' &nbsp;+&nbsp; Yield aluguel líq.: ' + str(round(inv["yield_liq_aa"],1)) + '% a.a.' if para_locacao else ''}
  &nbsp;=&nbsp; <b style="color:#B8860B;">{retorno_total_aa:.1f}% a.a.</b>
</p>
</div>
""", unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric(f"{'Retorno total' if para_locacao else 'Valorização'} (a.a.)",
                f"{retorno_total_aa:.1f}%", delta=f"{alpha_vs_cdi:+.1f}% vs CDI líq.")
    col2.metric("Cap Rate (NOI/Preço)",  f"{inv['cap_rate']:.2f}% a.a.")
    col3.metric("TIR do investimento",   f"{inv['tir']:.1f}% a.a.")
    col4.metric("Payback simples",       f"{inv['payback_anos']:.0f} anos")

    col5, col6, col7, col8 = st.columns(4)
    col5.metric("Aluguel potencial/mês", f"R$ {inv['aluguel_mensal']/1e3:.1f}k")
    col6.metric("NOI anual estimado",    f"R$ {inv['noi']/1e3:.0f}k")
    col7.metric("⏱ Vacuous period",      f"{inv['vacuous_days']} dias")
    col8.metric("💧 Desconto liquidez",  f"{inv['desconto_liquidez']:.1f}%")

    # Gráfico: Patrimônio total acumulado vs CDI
    st.markdown("---")
    st.markdown("### 📈 Retorno Total Acumulado — Imóvel vs CDI")
    anos_s  = projecao["anos"][1:]
    pat_t   = [v/1e6 for v in inv["pat_serie"]]
    cdi_s   = [valor_imovel*((1+CDI_ANUAL*0.85)**i)/1e6 for i in range(1, horizonte+1)]
    val_s   = [projecao["proj_real"][i]/1e6 for i in range(1, len(projecao["anos"]))]

    frt, art_ = plt.subplots(figsize=(11, 4))
    art_.plot(anos_s, pat_t, color="#B8860B", lw=3.5,
              label=f"Imóvel ({'val.+aluguel' if para_locacao else 'valorização'}) — {retorno_total_aa:.1f}% a.a.")
    if para_locacao:
        art_.plot(anos_s, val_s, color="#B8860B", lw=1.5, ls="--", alpha=0.5,
                  label=f"Só valorização — {cenarios['taxa_real']*100:.1f}% a.a.")
    art_.plot(anos_s, cdi_s, color="#4a9ced", lw=2.5, label=f"CDI líquido — {cdi_liq_pct:.1f}% a.a.")
    art_.fill_between(anos_s, cdi_s, pat_t,
                      where=[p>c for p,c in zip(pat_t,cdi_s)], alpha=.12, color="#28a745")
    art_.fill_between(anos_s, cdi_s, pat_t,
                      where=[p<=c for p,c in zip(pat_t,cdi_s)], alpha=.12, color="#dc3545")
    art_.set_facecolor("#0e1117"); frt.patch.set_facecolor("#0e1117")
    art_.tick_params(colors="white"); art_.set_xlabel("Ano", color="white")
    art_.set_ylabel("Patrimônio (R$ M)", color="white")
    art_.yaxis.set_major_formatter(FuncFormatter(lambda x,_: f"R$ {x:.1f}M"))
    art_.legend(facecolor="#1e2127", labelcolor="white", fontsize=9)
    st.pyplot(frt)

    pat_f  = inv["pat_serie"][-1] if inv["pat_serie"] else inv["val"]["imovel"]
    cdi_f  = inv["val"]["cdi"]
    delta_ = pat_f - cdi_f
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Patrimônio imóvel em {horizonte}a", f"R$ {pat_f/1e6:.2f}M")
    c2.metric(f"CDI líquido em {horizonte}a",       f"R$ {cdi_f/1e6:.2f}M")
    c3.metric("Vantagem do imóvel vs CDI",
              f"R$ {delta_/1e6:.2f}M", delta=f"+{(delta_/cdi_f)*100:.1f}%")

    # Simulação comprar vs alugar
    st.markdown("---")
    st.markdown("### 🏠 Simulação: Comprar vs. Alugar + Investir no CDI")
    fcv, acv = plt.subplots(figsize=(11, 4))
    acv.plot(anos_s, inv["serie_comprar"], color="#B8860B", lw=3,
             label=f"Comprar ({'val.+aluguel recebido' if para_locacao else 'valorização'})")
    acv.plot(anos_s, inv["serie_alugar"],  color="#4a9ced", lw=3,
             label="Alugar + CDI (−aluguel pago)")
    acv.fill_between(anos_s, inv["serie_alugar"], inv["serie_comprar"],
                     where=[c>a for c,a in zip(inv["serie_comprar"],inv["serie_alugar"])],
                     alpha=.12, color="#28a745")
    acv.fill_between(anos_s, inv["serie_alugar"], inv["serie_comprar"],
                     where=[c<=a for c,a in zip(inv["serie_comprar"],inv["serie_alugar"])],
                     alpha=.12, color="#dc3545")
    acv.set_facecolor("#0e1117"); fcv.patch.set_facecolor("#0e1117")
    acv.tick_params(colors="white"); acv.set_xlabel("Ano", color="white")
    acv.set_ylabel("Patrimônio líquido (R$ M)", color="white")
    acv.yaxis.set_major_formatter(FuncFormatter(lambda x,_: f"R$ {x:.1f}M"))
    acv.legend(facecolor="#1e2127", labelcolor="white", fontsize=9)
    st.pyplot(fcv)

    cf = inv["serie_comprar"][-1]
    af = inv["serie_alugar"][-1]
    vt = cf - af
    c1, c2, c3 = st.columns(3)
    c1.metric("Patrimônio — Comprar",    f"R$ {cf:.2f}M")
    c2.metric("Patrimônio — Alugar+CDI", f"R$ {af:.2f}M")
    c3.metric("Vantagem de comprar",     f"R$ {vt:.2f}M",
              delta=f"+{(vt/max(af,0.01))*100:.1f}%" if af > 0 else "–")
    st.info(f"💡 Comprando, o investidor acumula **R$ {cf:.2f}M** em {horizonte} anos. "
            f"Alugando de terceiros e aplicando no CDI, acumularia **R$ {af:.2f}M** "
            f"(CDI líquido menos aluguel pago reajustado por IGP-M). "
            f"**Vantagem de comprar: R$ {vt:.2f}M.**")

    # Benchmark por bairro — retorno total
    st.markdown("---")
    st.markdown("### 📍 Retorno Total por Bairro — Comparativo")
    st.caption("Retorno total = valorização realista + yield de aluguel líquido por bairro" if para_locacao
               else "Taxa de valorização realista por bairro (FipeZAP ponderado + Sotheby's)")
    bairros_all   = sorted(DADOS_HISTORICOS.keys())
    retornos_all  = [
        (todos_cenarios[b]["taxa_real"] + (DADOS_HISTORICOS[b]["aluguel_yield_m"]*12*0.85 if para_locacao else 0))*100
        for b in bairros_all
    ]
    cores_b = ["#B8860B" if b == bairro else "#4a6fa5" for b in bairros_all]
    fb, ab_ = plt.subplots(figsize=(12, 4))
    bars_b  = ab_.bar(bairros_all, retornos_all, color=cores_b, alpha=.85, width=.6)
    ab_.axhline(INFLACAO_ANUAL*100,   color="white",   lw=1.2, ls="--", alpha=.5, label="IPCA")
    ab_.axhline(cdi_liq_pct,          color="#4a9ced", lw=1.2, ls=":",  alpha=.6, label="CDI líq.")
    ab_.bar_label(bars_b, labels=[f"{t:.1f}%" for t in retornos_all],
                  color="white", fontsize=8, padding=3)
    ab_.set_facecolor("#0e1117"); fb.patch.set_facecolor("#0e1117")
    ab_.tick_params(colors="white"); ab_.set_ylabel("% a.a.", color="white")
    plt.xticks(rotation=35, ha="right", color="white", fontsize=8)
    ab_.legend(facecolor="#1e2127", labelcolor="white", fontsize=9)
    st.pyplot(fb)

    # Benchmark vs ativos financeiros
    st.markdown("---")
    st.markdown(f"### 📊 R$ {valor_imovel/1e6:.1f}M em {horizonte} anos — Benchmark Completo")
    ativos_l = {
        "imovel":          f"Imóvel\n{bairro}\n({'val.+aluguel' if para_locacao else 'só val.'})",
        "imovel_s_aluguel": f"Imóvel\n{bairro}\n(só val.)" if para_locacao else None,
        "imob":            "IMOB (B3)", "ifix": "IFIX", "ibov": "Ibovespa",
        "usd":             "Dólar (USD)", "selic": "Selic", "cdi": "CDI líq.",
        "igpm":            "IGP-M", "inflacao": "IPCA",
    }
    ativos_l = {k: v for k, v in ativos_l.items() if v is not None}
    vals_o   = sorted(ativos_l.keys(), key=lambda k: inv["val"].get(k, 0), reverse=True)
    labels_o = [ativos_l[k] for k in vals_o]
    valores_o = [inv["val"].get(k, 0)/1e6 for k in vals_o]
    cores_o   = [
        "#B8860B" if k=="imovel" else "#c8a020" if k=="imovel_s_aluguel" else
        "#5cb85c" if k in ("imob","ifix","ibov") else "#e8b84b" if k=="usd" else "#4a9ced"
        for k in vals_o
    ]
    fa, aa_ = plt.subplots(figsize=(11, 4))
    bars_a  = aa_.bar(labels_o, valores_o, color=cores_o, alpha=.85)
    aa_.bar_label(bars_a, labels=[f"R$ {v:.1f}M" for v in valores_o],
                  color="white", fontsize=8.5, padding=3)
    aa_.set_facecolor("#0e1117"); fa.patch.set_facecolor("#0e1117")
    aa_.tick_params(colors="white"); aa_.set_ylabel("Valor final (R$ M)", color="white")
    plt.xticks(color="white", fontsize=8)
    st.pyplot(fa)

    with st.expander("📐 Premissas dos Cálculos"):
        st.markdown(f"""
<div class='projection-card'>
<ul>
<li><b>{'Retorno total' if para_locacao else 'Valorização'}:</b> {cenarios['taxa_real']*100:.1f}% a.a.
  {' + yield aluguel líq. ' + str(round(inv["yield_liq_aa"],1)) + '% a.a. = ' + str(round(retorno_total_aa,1)) + '% a.a.' if para_locacao else ''}.</li>
<li><b>Cap Rate / NOI:</b> aluguel bruto − (condomínio R$38/m²/mês + IPTU 0,15%/a + manutenção 0,5%/a).</li>
<li><b>TIR:</b> fluxo NOI reajustado por IPCA + venda no ano {horizonte} (−6% custos), entrada +4% ITBI/cartório.</li>
<li><b>Simulação comprar vs. alugar:</b> CDI líquido ({cdi_liq_pct:.1f}% a.a.) menos aluguel pago (reajuste IGP-M {IGPM_ANUAL*100:.1f}% a.a.).</li>
<li><b>IMOB:</b> {IMOB_ANUAL*100:.1f}% | <b>IFIX:</b> {IFIX_ANUAL*100:.1f}% | <b>Ibovespa:</b> {IBOV_ANUAL_HIST*100:.0f}% (hist.) | <b>USD:</b> {USD_APRECIACAO*100:.0f}% | <b>IGP-M:</b> {IGPM_ANUAL*100:.1f}% a.a.</li>
</ul>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4
# ══════════════════════════════════════════════════════════════════════════════
with t4:
    st.subheader("Projeções Detalhadas por Cenário")
    label_col = "Retorno total" if para_locacao else "Valorização"
    df_proj = pd.DataFrame({
        "Ano":                         projecao["anos"],
        f"Conservador ({label_col})":  [f"R$ {x/1e6:.2f}M" for x in projecao["proj_cons"]],
        f"Realista ({label_col})":     [f"R$ {x/1e6:.2f}M" for x in projecao["proj_real"]],
        f"Otimista ({label_col})":     [f"R$ {x/1e6:.2f}M" for x in projecao["proj_otim"]],
        "IPCA":                        [f"R$ {x/1e6:.2f}M" for x in projecao["proj_infl"]],
        "CDI líquido":                 [f"R$ {x/1e6:.2f}M" for x in projecao["proj_cdi"]],
    })
    st.dataframe(df_proj, use_container_width=True)

    col1, col2, col3 = st.columns(3)
    col1.metric(f"Conservador — {projecao['taxa_cons']:.1f}% a.a.",
                f"R$ {projecao['proj_cons'][-1]/1e6:.2f}M")
    col2.metric(f"Realista — {projecao['taxa_real']:.1f}% a.a.",
                f"R$ {projecao['proj_real'][-1]/1e6:.2f}M",
                delta=f"+{projecao['ganho_acum']:.1f}%")
    col3.metric(f"Otimista — {projecao['taxa_otim']:.1f}% a.a.",
                f"R$ {projecao['proj_otim'][-1]/1e6:.2f}M")

    if para_locacao:
        st.markdown("#### Renda de Aluguel Acumulada — Cenário Realista")
        renda_acum, acum = [], 0.0
        for i in range(1, horizonte + 1):
            acum += inv["noi"] * ((1 + INFLACAO_ANUAL) ** i)
            renda_acum.append(acum)
        f4, a4 = plt.subplots(figsize=(11, 3))
        a4.fill_between(projecao["anos"][1:], [v/1e6 for v in renda_acum], alpha=.35, color="#B8860B")
        a4.plot(projecao["anos"][1:], [v/1e6 for v in renda_acum],
                color="#B8860B", lw=2.5, marker="o", markersize=5)
        a4.set_facecolor("#0e1117"); f4.patch.set_facecolor("#0e1117")
        a4.tick_params(colors="white"); a4.set_xlabel("Ano", color="white")
        a4.set_ylabel("NOI acumulado (R$ M)", color="white")
        a4.yaxis.set_major_formatter(FuncFormatter(lambda x,_: f"R$ {x:.1f}M"))
        st.pyplot(f4)
        total_renda = renda_acum[-1] if renda_acum else 0
        st.info(
            f"💡 Em {horizonte} anos o imóvel pode gerar **R$ {total_renda/1e6:.2f}M** em renda operacional "
            f"acumulada (NOI reajustado por IPCA). Somando à valorização "
            f"(R$ {projecao['proj_real'][-1]/1e6:.2f}M), retorno total estimado: "
            f"**R$ {(projecao['proj_real'][-1] + total_renda)/1e6:.2f}M**."
        )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5
# ══════════════════════════════════════════════════════════════════════════════
with t5:
    st.subheader(f"Inteligência de Mercado Curada por IA — {bairro}")
    if noticias:
        sents   = [n["ia_report"]["sentimento"] for n in noticias]
        confis  = [n["ia_report"].get("confianca","MEDIA") for n in noticias]
        total_n = len(sents)
        otim = sents.count("OTIMISTA")
        pess = sents.count("PESSIMISTA")
        neut = sents.count("NEUTRO")
        alta = confis.count("ALTA")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Notícias curadas", total_n)
        c2.metric("Otimistas",   otim, delta=f"{otim/total_n*100:.0f}%")
        c3.metric("Pessimistas", pess, delta=f"{pess/total_n*100:.0f}%")
        c4.metric("Neutras",     neut)
        c5.metric("Alta confiança", alta)
        st.divider()
        for n in noticias:
            rep   = n["ia_report"]
            color = {"OTIMISTA":"#28a745","PESSIMISTA":"#dc3545"}.get(rep["sentimento"],"#6c757d")
            conf  = rep.get("confianca","MEDIA")
            conf_icon = "🟢" if conf=="ALTA" else "🟡" if conf=="MEDIA" else "🔴"
            with st.expander(f"{conf_icon} {n['title'][:88]}…"):
                st.markdown(f"<div class='sentiment-tag' style='background:{color}'>{rep['sentimento']}</div>",
                            unsafe_allow_html=True)
                st.markdown(f"<div class='mbras-insight'>Insight: {rep['insight']}</div>",
                            unsafe_allow_html=True)
                if n.get("description"):
                    st.write(f"_{n['description'][:280]}…_")
                st.markdown(f"[Ler notícia completa]({n['url']})")
    else:
        st.info(f"Nenhuma notícia relevante encontrada para {bairro} no momento.")

st.caption(
    f"Fontes: Zap Imóveis ({dados_zap['status']}), FipeZAP, SECOVI-SP, "
    "Bossa Nova Sotheby's, ABECIP, B3, Banco Central | MBRAS Wealth Intelligence v4"
)