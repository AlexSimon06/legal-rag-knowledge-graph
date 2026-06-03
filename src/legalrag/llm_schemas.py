"""
Definiert die JSON-Schemas für die strukturierten LLM-Calls
"""

#Imports
from __future__ import annotations
from typing import Any

#Definiert das JSON-Schema für die Concept-Extraktion
CONCEPT_EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["concepts"],
    "properties": {
        "concepts": {
            "type": "array",
            "maxItems": 15,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["label", "concept_type", "relation", "confidence", "evidence"],
                "properties": {
                    "label": {
                        "type": "string",
                        "description": "Prägnanter juristischer Begriff, Nominativ Singular, 1-4 Wörter.",
                    },
                    "concept_type": {
                        "type": "string",
                        "enum": ["legal_concept", "procedural_concept"],
                    },
                    "relation": {
                        "type": "string",
                        "enum": ["MENTIONS", "DEFINES"],
                        "description": "DEFINES wenn der Fall den Begriff definiert/präzisiert, sonst MENTIONS.",
                    },
                    "confidence": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                    },
                    "evidence": {
                        "type": "string",
                        "description": "Ein kurzer wörtlicher Beleg aus dem Falltext (max. 200 Zeichen).",
                    },
                },
            },
        }
    },
}


#Definiert das JSON-Schema für die Parent-Generierung
PARENT_GENERATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["parent_label", "parent_type"],
    "properties": {
        "parent_label": {
            "type": "string",
            "description": "Ein generischer Oberbegriff, der alle Cluster-Labels subsumiert (1-3 Wörter).",
        },
        "parent_type": {
            "type": "string",
            "enum": ["legal_concept", "procedural_concept"],
        },
    },
}


#Definiert das JSON-Schema für die Topic-Generierung (S9)
TOPIC_GENERATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["topic_label", "topic_type"],
    "properties": {
        "topic_label": {
            "type": "string",
            "description": (
                "Gemeinsames Topic-Label, das alle Parent-Labels im Cluster "
                "inhaltlich zusammenfasst (1-3 Wörter)."
            ),
        },
        "topic_type": {
            "type": "string",
            "enum": ["legal_concept", "procedural_concept"],
        },
    },
}
