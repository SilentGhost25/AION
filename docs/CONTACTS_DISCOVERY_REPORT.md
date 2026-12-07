# AION Contacts Feature Discovery Report

**Date:** 2026-12-04  
**Original Repository:** `c:\Users\Tarun J\OneDrive\Desktop\AION`  
**Status:** **No Contacts / Directory / People Management Feature Exists**

---

## 1. Search Scope & Exact File Paths

A full read-only search was performed across the entire original AION repository (`frontend/`, `api/`, `core/`, `database/`, `v0_1/`, `aion-embeddings/`, `tests/`, `scripts/`, `configs/`), searching for:
`contact`, `faculty`, `teacher`, `author`, `contributor`, `people`, `user`, `recipient`, `coordinator`, `staff`, `directory`, `email`, `phone`.

### Result
**No contacts-related feature, page, dialog, API endpoint, database table, or data model exists anywhere in the original AION repository.**

### Closest Related Artifacts Found (Non-Contacts)
- **Frontend (Single Hardcoded Teacher Profile & Types):**
  - `frontend/src/App.tsx` (routes: `/`, `/generate`, `/materials`, `/knowledge`, `/syllabus`, `/history`, `/settings`, `/learning`, `/review`, `/preview`, `/analytics`, `/login`)
  - `frontend/src/store/context/profile-context.tsx` — single hardcoded `DEFAULT_PROFILE` (`Dr. John Doe`) with `subjects` state
  - `frontend/src/types/index.ts` — defines `Teacher`, `TeacherSubject`, and `InstitutionSettings` TypeScript interfaces
  - `frontend/src/components/Layout/Sidebar.tsx` — displays current logged-in faculty name & designation from `useProfile()`
  - `frontend/src/pages/Dashboard/Dashboard.tsx` — displays `Teacher Profile + My Subjects` with an `Add Subject` dialog
  - `frontend/src/api/client.ts` — backend API client (no `/contacts`, `/users`, or `/faculty` methods)
  - `frontend/lib/api-spec/openapi.yaml` — OpenAPI 3.1 spec (only `/healthz` and `/paper/generate`)

- **Backend / Database (Unused Relational Schema Only):**
  - `database/schema.sql` (and `database/migrations/001_integrated_schema.sql`) — defines PostgreSQL `users`, `institutions`, `departments`, `examiner_profiles`, and `faculty_reviews` tables, not exposed via any Flask/FastAPI route in `aion_api.py`, `api/v1/*`, or `aion-embeddings/api/server.py`.
  - `aion_api.py` & `api/v1/__init__.py` — zero user/contact/faculty routes.

---

## 2. Feature Architecture & Dependency Graph
No contacts architecture or dependency graph exists in AION. Adjacent single-teacher profile state flows only from `ProfileProvider` (`profile-context.tsx`) to `Sidebar.tsx` and `Dashboard.tsx` in memory (no persistence).

---

## 3. Original Data Model
- **Contacts Data Model:** None exists.
- **Adjacent `Teacher` (`frontend/src/types/index.ts`):** `id`, `name`, `email`, `designation`, `employeeId`, `department` (unused at runtime).
- **Adjacent `TeacherProfile` (`profile-context.tsx`):** `name`, `designation`, `employeeId`, `department`, `subjects`.
- **Adjacent `users` table (`database/schema.sql`, unused):** `user_id`, `institution_id`, `email`, `role`, `name`, `created_at`, `updated_at`.

---

## 4. Original Routes & API Contracts
- No `/contacts`, `/faculty`, `/people`, `/users`, or `/directory` routes exist on frontend or backend.

---

## 5. CRUD Behavior & UI
- No Contacts CRUD, search, filter, dialog, or page exists in `frontend/src/pages/` or `frontend/artifacts/qp-generator/src/`.

---

## 6. Related Workflows & Tests
- **Paper Generation / Export:** Does not reference contacts, recipients, coordinators, or email addresses.
- **Tests:** Zero contacts/faculty tests exist.
