# Tasks: Hybrid RAG Search Engine

**Input**: Design documents from `specs/001-hybrid-rag-qdrant/`
**Prerequisites**: plan.md, spec.md, data-model.md, contracts/
**Branch**: `001-hybrid-rag-qdrant`

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (US1-US5)
- Include exact file paths in descriptions

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Project initialization and basic structure

- [x] T001 Create `rag/` module directory structure
- [x] T002 Create `rag/__init__.py` with module exports
- [x] T003 Create `rag_skills/hybrid-rag/` directory structure
- [x] T004 [P] Add dependencies to pyproject.toml: qdrant-client, rank-bm25, langchain-core, langchain-anthropic, anthropic
- [x] T005 [P] Configure pytest in pyproject.toml

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Core infrastructure that MUST be complete before ANY user story

**⚠️ CRITICAL**: No user story work can begin until this phase is complete

- [x] T006 [P] Create `rag/models.py` with dataclasses: Document, Chunk, Query, FusedResult
- [x] T007 [P] Create `rag/exceptions.py` with custom exceptions: FileFormatError, FileSizeError, ParseError, IndexError
- [x] T008 Create `rag/config.py` with environment variable configuration
- [x] T009 Create `rag/constants.py` with RRF_K=60, OVERLAP_CHARS=50, MAX_FILE_SIZE=10MB

**Checkpoint**: Foundation ready - user story implementation can now begin

---

## Phase 3: User Story 1 - 多策略文档检索 (Priority: P1) 🎯 MVP

**Goal**: 实现混合搜索核心：Qdrant HNSW + BM25 + RRF 融合

**Independent Test**: 提交包含技术术语的查询，验证结果同时来自向量和 BM25 检索

### Implementation for User Story 1

- [x] T010 [P] [US1] Create `rag/vector_store.py` with QdrantHNSWStore class
- [x] T011 [P] [US1] Create `rag/bm25_search.py` with BM25Search class
- [x] T012 [US1] Create `rag/fusion.py` with RRFFusion class (k=60)
- [x] T013 [US1] Implement `hybrid_search()` method combining vector + BM25 + RRF
- [x] T014 [US1] Implement result deduplication logic
- [x] T015 [US1] Add error handling for Qdrant/BM25 connection failures

**Checkpoint**: 混合搜索功能完整，可独立测试验证

---

## Phase 4: User Story 2 - Markdown 文档上传与切块 (Priority: P2)

**Goal**: 实现 `/upload` 命令，支持 Markdown H2 切块

**Independent Test**: 上传包含多个 H2 的 Markdown 文件，验证按 H2 边界切分且有 50 字符重叠

### Implementation for User Story 2

- [x] T016 [P] [US2] Create `rag/chunker.py` with MarkdownChunker class
- [x] T017 [US2] Implement H1/H2 extraction from Markdown
- [x] T018 [US2] Implement chunk generation with 50-char overlap
- [x] T019 [US2] Create `rag/uploader.py` with `upload_document()` function
- [x] T020 [US2] Implement file validation (format, size < 10MB)
- [x] T021 [US2] Add error output format with [FAILED] prefix
- [x] T022 [US2] Integrate with vector_store for indexing

**Checkpoint**: 文档上传和切块功能完整，可独立测试验证

---

## Phase 5: User Story 3 - 智能文档切块 (Priority: P3)

**Goal**: 增强切块策略，支持语义边界和递归切块

**Independent Test**: 上传长文档或代码块文档，验证递归切块和结构保留

### Implementation for User Story 3

- [x] T023 [P] [US3] Add recursive chunking in `rag/chunker.py`
- [x] T024 [US3] Implement semantic boundary detection
- [x] T025 [US3] Add code block boundary respect in chunker
- [x] T026 [US3] Implement chunk size validation and subdivision

**Checkpoint**: 智能切块功能完整，与 US2 集成后可测试

---

## Phase 6: User Story 4 - 查询扩展与改写 (Priority: P4)

**Goal**: 实现 Query Rewrite 模块，生成多视角扩展查询

**Independent Test**: 提交单术语查询，验证生成至少 3 个扩展查询

### Implementation for User Story 4

- [x] T027 [P] [US4] Create `rag/query_rewrite.py` with QueryRewrite class
- [x] T028 [US4] Implement LLM-based query expansion (broader, narrower, synonyms)
- [x] T029 [US4] Integrate with hybrid_search for multi-query retrieval
- [x] T030 [US4] Add query count configuration (default: 3 variants)

**Checkpoint**: Query Rewrite 功能完整，可独立测试验证

---

## Phase 7: User Story 5 - 引用追踪与来源映射 (Priority: P5)

**Goal**: 实现引用溯源，答案片段与原文映射

**Independent Test**: 生成带引用的答案，验证每个引用可追溯到源文档

### Implementation for User Story 5

- [x] T031 [P] [US5] Create `rag/citation.py` with CitationTracker class
- [x] T032 [US5] Implement answer segment to source mapping
- [x] T033 [US5] Add inline citation format [1], [2], etc.
- [x] T034 [US5] Implement source info display (h1_title, h2_title, excerpt)
- [x] T035 [US5] Create `rag/answer_generator.py` for LLM answer generation with citations

**Checkpoint**: 引用溯源功能完整，可独立测试验证

---

## Phase 8: RAG Pipeline 编排

**Goal**: 整合所有模块为完整 RAG Pipeline

- [x] T036 [P] Create `rag/pipeline.py` with HybridRAGPipeline class
- [x] T037 [US1-US5] Wire up: upload → chunk → index → search → rewrite → retrieve → fuse → answer → cite
- [x] T038 Add pipeline configuration and initialization

---

## Phase 9: LangChain Skill 集成

**Goal**: 将 RAG 功能封装为 LangChain Skill

- [x] T039 [P] Create `rag_skills/hybrid-rag/SKILL.md` with YAML frontmatter
- [x] T040 [P] Create `rag_skills/hybrid-rag/scripts/index.sh` for document indexing
- [x] T041 [P] Create `rag_skills/hybrid-rag/scripts/search.sh` for hybrid search
- [x] T042 Create `rag_skills/hybrid-rag/scripts/upload.sh` for file upload
- [ ] T043 Update SkillLoader to discover hybrid-rag skill (deferred - requires agent integration)

---

## Phase 10: Polish & Cross-Cutting Concerns

**Purpose**: Improvements that affect multiple user stories

- [x] T044 [P] Add comprehensive logging in all modules
- [x] T045 [P] Create unit tests in `tests/unit/test_chunker.py`
- [x] T046 [P] Create unit tests in `tests/unit/test_fusion.py`
- [x] T047 [P] Create unit tests in `tests/unit/test_citation.py`
- [x] T048 Create integration test in `tests/integration/test_rag_pipeline.py`
- [x] T049 Update CLAUDE.md with rag module documentation
- [x] T050 Add `rag/__all__.py` for clean module exports (via __init__.py)

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies - can start immediately
- **Foundational (Phase 2)**: Depends on Setup - BLOCKS all user stories
- **User Stories (Phase 3-7)**: All depend on Foundational phase
- **Pipeline (Phase 8)**: Depends on all user stories complete
- **Skill Integration (Phase 9)**: Depends on Pipeline complete
- **Polish (Phase 10)**: Depends on all components complete

### User Story Dependencies

| Story | Dependencies | Independent |
|-------|--------------|-------------|
| US1 (P1) | Phase 2 | ✅ Yes |
| US2 (P2) | Phase 2 | ✅ Yes |
| US3 (P3) | Phase 2 + US2 | Partial |
| US4 (P4) | Phase 2 + US1 | Partial |
| US5 (P5) | Phase 2 + US1 | Partial |

### Parallel Opportunities

- **Phase 1**: T001-T005 can run in parallel
- **Phase 2**: T006-T007 can run in parallel
- **Phase 3**: T010-T011 can run in parallel
- **Phase 7**: T031-T032 can run in parallel
- **Phase 9**: T039-T041 can run in parallel
- **Phase 10**: T044-T047 can run in parallel

---

## Parallel Example: User Story 1

```bash
# Launch vector_store and bm25_search in parallel:
Task: "Create rag/vector_store.py with QdrantHNSWStore class"
Task: "Create rag/bm25_search.py with BM25Search class"

# Then run fusion after both complete:
Task: "Create rag/fusion.py with RRFFusion class (k=60)"
```

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Complete Phase 1: Setup
2. Complete Phase 2: Foundational (CRITICAL - blocks all stories)
3. Complete Phase 3: User Story 1 (Hybrid Search MVP)
4. **STOP and VALIDATE**: Test hybrid search independently
5. Deploy/demo MVP

### Incremental Delivery

1. Setup + Foundational → Foundation ready
2. Add US1 → Test → Deploy (MVP: Hybrid Search)
3. Add US2 → Test → Deploy (Add Upload)
4. Add US3 → Test → Deploy (Add Smart Chunking)
5. Add US4 → Test → Deploy (Add Query Rewrite)
6. Add US5 → Test → Deploy (Add Citations)
7. Each story adds value without breaking previous stories

---

## Notes

- **[P]** tasks = different files, no dependencies, can parallelize
- **[Story]** label maps task to specific user story for traceability
- Each user story should be independently completable and testable
- US1 (Hybrid Search) is the MVP core - implement first
- US2 (Upload & Chunking) is the data ingestion path - implement second
- Commit after each task or logical group
- Stop at any checkpoint to validate story independently
