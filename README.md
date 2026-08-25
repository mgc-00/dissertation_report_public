# ESL Tutor, AI System Comparison

A comparative AI project evaluating two GPT-4-based ESL tutoring systems designed to support Korean L1 learners of English.

## Project Summary

This project compares two approaches to building an AI-powered ESL tutor:

| System | Description |
|---|---|
| **System A** | Prompt-engineered general-purpose LLM without external retrieval |
| **System B** | Retrieval-augmented generation (RAG) system using a domain-specific knowledge base |

The goal was to explore how system architecture influences tutoring quality, adaptive feedback, and learner support in an English language learning context.

The project focuses on:
- adaptive pedagogical feedback
- L1-aware error handling
- conversational tutoring workflows
- retrieval-enhanced response generation
- comparative analysis of tutor performance

## Features

- Two distinct AI tutor implementations for side-by-side comparison
- Prompt-engineered tutoring workflow
- RAG pipeline with a structured knowledge base
- Support for Korean L1 learner-specific error patterns
- Automated logging and analysis scripts for evaluation
- Chainlit-based interactive frontend

## Tech Stack

- Python
- Chainlit
- OpenAI / GPT-based workflows
- Retrieval-augmented generation (RAG)
- Embeddings and vector search
- NumPy
- CSV-based evaluation and analysis

## Repository Structure

```text
ESL_tutor/
├── knowledge_base/        # Domain-specific tutoring knowledge
├── public/                # Static frontend assets
├── avatars/               # Tutor image assets
├── system_a.py            # General-purpose prompt-engineered tutor
├── system_b.py            # RAG-based tutor
├── system_a_chainlit.py   # Chainlit interface for System A
├── system_b_chainlit.py   # Chainlit interface for System B
├── load_knowledge_base.py
├── precompute_embeddings.py
├── analyse_results.py
├── requirements.txt
└── README.md
