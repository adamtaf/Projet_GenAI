"""Serveur MCP de démonstration simulant le service de maintenance (GMAO) — Livrables L3.2 & L3.5."""

import hashlib
import hmac
import json
import os
from datetime import datetime
from mcp.server.fastmcp import FastMCP

# Clé secrète partagée pour signer et vérifier les jetons d'approbation humaine
APPROVAL_SECRET = os.environ.get("SAV_APPROVAL_SECRET", "yanmar-sav-secret-2026")

server = FastMCP(
    "maintenance-gmao-yanmar",
    host="127.0.0.1",
    port=8000,
    stateless_http=True,
    json_response=True,
)

# =====================================================================
# BASE DE DONNÉES SIMULÉE (GMAO & CONTRÔLE D'ACCÈS)
# =====================================================================

AUTHORIZED_USERS = {
    "tech_karim": {"nom": "Karim Benali", "role": "technicien"},
    "sup_nadia": {"nom": "Nadia Mansouri", "role": "superviseur"},
    "guest_visitor": {"nom": "Visiteur Externe", "role": "observateur"},
}

ALLOWED_WRITE_ROLES = {"technicien", "superviseur"}

EQUIPMENT_HISTORY_DB: dict[str, list[dict]] = {
    "YANMAR-6LY3-01": [
        {
            "date": "2026-05-14",
            "type": "Maintenance préventive (500h)",
            "details": "Vidange huile moteur SAE 15W40, remplacement filtre à huile et filtre à carburant.",
            "technicien": "tech_karim",
        },
        {
            "date": "2026-09-02",
            "type": "Inspection circuit refroidissement",
            "details": "Contrôle échangeur thermique et remplacement turbine pompe eau de mer.",
            "technicien": "sup_nadia",
        },
    ],
    "YANMAR-6LY3-02": [
        {
            "date": "2026-07-20",
            "type": "Intervention corrective",
            "details": "Remplacement capteur de pression de suralimentation (code défaut P0236).",
            "technicien": "tech_karim",
        },
    ],
    "YANMAR-6LY3-03": [
        {
            "date": "2026-10-11",
            "type": "Révision annuelle",
            "details": "Contrôle jeu aux soupapes et tarage injecteurs. RAS.",
            "technicien": "sup_nadia",
        },
    ],
}

OPEN_TICKETS_DB: dict[str, list[dict]] = {
    "YANMAR-6LY3-01": [],
    "YANMAR-6LY3-02": [
        {
            "ticket_id": "TK-2026-001",
            "equipment_id": "YANMAR-6LY3-02",
            "title": "Surchauffe liquide de refroidissement à plein régime",
            "description": "Température coolant atteint 98°C à 3200 tr/min. Vérifier ouverture thermostat.",
            "status": "OUVERT",
            "created_by": "sup_nadia",
            "created_at": "2026-11-28T09:15:00",
        }
    ],
    "YANMAR-6LY3-03": [],
}

# Registre d'idempotence : empreinte_contenu -> objet ticket déjà créé
IDEMPOTENCY_REGISTRY: dict[str, dict] = {}
TICKET_COUNTER = 2


# =====================================================================
# FONCTIONS DE SÉCURITÉ & IDEMPOTENCE (L3.5)
# =====================================================================

def compute_payload_signature(
    user_id: str, equipment_id: str, title: str, description: str
) -> str:
    """Calcule la signature HMAC-SHA256 liée à l'utilisateur et au contenu exact."""
    canonical = (
        f"{user_id.strip()}|"
        f"{equipment_id.strip().upper()}|"
        f"{title.strip()}|"
        f"{description.strip()}"
    )
    return hmac.new(
        APPROVAL_SECRET.encode("utf-8"),
        canonical.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def compute_idempotency_key(equipment_id: str, title: str, description: str) -> str:
    """Calcule une empreinte déterministe du ticket pour empêcher les doublons."""
    normalized = (
        f"{equipment_id.strip().upper()}|"
        f"{title.strip().lower()}|"
        f"{description.strip().lower()}"
    )
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:20]


# =====================================================================
# OUTILS EXPOSÉS VIA MCP (L3.2)
# =====================================================================

@server.tool()
def get_equipment_history(equipment_id: str) -> str:
    """Consulte l'historique des interventions de maintenance d'un équipement."""
    eq_id = equipment_id.strip().upper()
    if eq_id not in EQUIPMENT_HISTORY_DB:
        return json.dumps(
            {
                "found": False,
                "equipment_id": eq_id,
                "message": f"Équipement {eq_id} inconnu dans la base GMAO.",
                "history": [],
            },
            ensure_ascii=False,
        )

    return json.dumps(
        {
            "found": True,
            "equipment_id": eq_id,
            "history": EQUIPMENT_HISTORY_DB[eq_id],
        },
        ensure_ascii=False,
    )


@server.tool()
def get_open_tickets(equipment_id: str) -> str:
    """Liste les tickets de maintenance actuellement ouverts pour un équipement."""
    eq_id = equipment_id.strip().upper()
    tickets = OPEN_TICKETS_DB.get(eq_id, [])
    return json.dumps(
        {
            "equipment_id": eq_id,
            "open_count": len(tickets),
            "open_tickets": tickets,
        },
        ensure_ascii=False,
    )


@server.tool()
def create_ticket(
    equipment_id: str,
    title: str,
    description: str,
    approval_token: str,
) -> str:
    """
    Crée un ticket de maintenance uniquement après vérification :
    1. Autorisation de l'utilisateur (RBAC)
    2. Intégrité cryptographique du contenu approuvé (HMAC-SHA256)
    3. Idempotence (prévention des doublons)
    """
    global TICKET_COUNTER

    eq_id = equipment_id.strip().upper()
    clean_title = title.strip()
    clean_desc = description.strip()

    if not clean_title or not clean_desc:
        return json.dumps(
            {
                "success": False,
                "error_code": "INVALID_PAYLOAD",
                "message": "Le titre et la description du ticket sont obligatoires.",
            },
            ensure_ascii=False,
        )

    # 1. Extraction et format du jeton (<user_id>:<signature_hmac>)
    if not approval_token or ":" not in approval_token:
        return json.dumps(
            {
                "success": False,
                "error_code": "MISSING_OR_MALFORMED_TOKEN",
                "message": "Jeton d'approbation humaine manquant ou mal formé.",
            },
            ensure_ascii=False,
        )

    user_id, provided_sig = approval_token.split(":", 1)
    user_id = user_id.strip()

    # 2. Contrôle d'autorisation (RBAC)
    user_info = AUTHORIZED_USERS.get(user_id)
    if not user_info:
        return json.dumps(
            {
                "success": False,
                "error_code": "UNKNOWN_USER",
                "message": f"Utilisateur '{user_id}' non reconnu par le service de maintenance.",
            },
            ensure_ascii=False,
        )

    if user_info["role"] not in ALLOWED_WRITE_ROLES:
        return json.dumps(
            {
                "success": False,
                "error_code": "FORBIDDEN_ROLE",
                "message": (
                    f"Accès refusé : l'utilisateur '{user_info['nom']}' "
                    f"(rôle '{user_info['role']}') n'est pas habilité à créer des tickets."
                ),
            },
            ensure_ascii=False,
        )

    # 3. Vérification de l'intégrité du contenu exact approuvé
    expected_sig = compute_payload_signature(user_id, eq_id, clean_title, clean_desc)
    if not hmac.compare_digest(provided_sig, expected_sig):
        return json.dumps(
            {
                "success": False,
                "error_code": "TOKEN_CONTENT_MISMATCH",
                "message": (
                    "Rejet de sécurité : le contenu du ticket ne correspond pas "
                    "au contenu exact signé lors de l'approbation humaine."
                ),
            },
            ensure_ascii=False,
        )

    # 4. Prévention des doublons par idempotence
    idempotency_key = compute_idempotency_key(eq_id, clean_title, clean_desc)
    if idempotency_key in IDEMPOTENCY_REGISTRY:
        existing_ticket = IDEMPOTENCY_REGISTRY[idempotency_key]
        return json.dumps(
            {
                "success": True,
                "idempotent_replay": True,
                "message": (
                    f"Doublon évité (idempotence) : le ticket {existing_ticket['ticket_id']} "
                    "existe déjà pour ce contenu exact."
                ),
                "ticket": existing_ticket,
            },
            ensure_ascii=False,
        )

    # 5. Création effective du ticket dans la GMAO
    ticket_id = f"TK-2026-{TICKET_COUNTER:03d}"
    TICKET_COUNTER += 1

    new_ticket = {
        "ticket_id": ticket_id,
        "equipment_id": eq_id,
        "title": clean_title,
        "description": clean_desc,
        "status": "OUVERT",
        "created_by": user_id,
        "created_by_name": user_info["nom"],
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "idempotency_key": idempotency_key,
    }

    OPEN_TICKETS_DB.setdefault(eq_id, []).append(new_ticket)
    IDEMPOTENCY_REGISTRY[idempotency_key] = new_ticket

    return json.dumps(
        {
            "success": True,
            "idempotent_replay": False,
            "message": f"Ticket {ticket_id} créé et enregistré avec succès dans la GMAO.",
            "ticket": new_ticket,
        },
        ensure_ascii=False,
    )


if __name__ == "__main__":
    server.run(transport="streamable-http")