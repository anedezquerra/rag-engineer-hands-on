"""DocuMind: the Chapter 8 capstone reference implementation.

A production-style RAG assistant that ties together the whole book:
hybrid retrieval + re-ranking (Ch. 3-4), grounded cited generation (Ch. 1),
history-aware conversation, and automated evaluation (Ch. 7).

Run the chat CLI from the code/ directory:

    python -m capstone.app

Evaluate against the labeled set:

    python -m capstone.evaluate
"""
