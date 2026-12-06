-- Unpause initial schema: full 6-table design from TASKS.md §1, adapted to Supabase.
-- Applied via Supabase SQL editor or `supabase db push`.

-- ============ profiles ============
-- Mirrors auth.users with display data; auto-filled from OAuth metadata.
create table if not exists public.profiles (
  id uuid primary key references auth.users (id) on delete cascade,
  display_name text,
  avatar_url text,
  created_at timestamptz not null default now()
);

alter table public.profiles enable row level security;

create policy "profiles: select own"
  on public.profiles for select
  using (auth.uid () = id);

create policy "profiles: update own"
  on public.profiles for update
  using (auth.uid () = id);

-- Auto-create a profile row whenever a user signs up (Google metadata
-- provides display name and avatar for free).
create or replace function public.handle_new_user ()
returns trigger
language plpgsql
security definer
set search_path = public
as $$
begin
  insert into public.profiles (id, display_name, avatar_url)
  values (
    new.id,
    coalesce(new.raw_user_meta_data ->> 'full_name', new.raw_user_meta_data ->> 'name', new.email),
    new.raw_user_meta_data ->> 'avatar_url'
  )
  on conflict (id) do nothing;
  return new;
end;
$$;

create trigger on_auth_user_created
  after insert on auth.users
  for each row execute function public.handle_new_user ();

-- ============ oauth_accounts ============
-- Links a user to an external identity (Google). Written by the auth callback.
create table if not exists public.oauth_accounts (
  provider text not null,
  provider_account_id text not null,
  user_id uuid not null references auth.users (id) on delete cascade,
  created_at timestamptz not null default now (),
  primary key (provider, provider_account_id)
);

alter table public.oauth_accounts enable row level security;

create policy "oauth_accounts: select own"
  on public.oauth_accounts for select
  using (auth.uid () = user_id);

create policy "oauth_accounts: insert own"
  on public.oauth_accounts for insert
  with check (auth.uid () = user_id);

-- ============ interview_sessions ============
create table if not exists public.interview_sessions (
  id uuid primary key default gen_random_uuid (),
  user_id uuid not null references auth.users (id) on delete cascade,
  role text not null default 'Practice interview',
  mode text not null default 'adaptive'
    check (mode in ('adaptive', 'free')),
  voice_id text,
  duration_ms bigint,
  created_at timestamptz not null default now ()
);

create index interview_sessions_user_created_idx
  on public.interview_sessions (user_id, created_at desc);

alter table public.interview_sessions enable row level security;

create policy "sessions: select own"
  on public.interview_sessions for select
  using (auth.uid () = user_id);

create policy "sessions: insert own"
  on public.interview_sessions for insert
  with check (auth.uid () = user_id);

create policy "sessions: delete own"
  on public.interview_sessions for delete
  using (auth.uid () = user_id);

-- ============ interview_turns ============
create table if not exists public.interview_turns (
  id uuid primary key default gen_random_uuid (),
  session_id uuid not null references public.interview_sessions (id) on delete cascade,
  turn_index int not null,
  question text not null,
  answer_text text,
  followup_question text,
  followup_answer text,
  followups jsonb not null default '[]'::jsonb,
  tags text [] not null default '{}',
  delivery jsonb,
  feedback jsonb
);

create index interview_turns_session_idx
  on public.interview_turns (session_id, turn_index);

alter table public.interview_turns enable row level security;

create policy "turns: select own"
  on public.interview_turns for select
  using (
    exists (
      select 1 from public.interview_sessions s
      where s.id = interview_turns.session_id and s.user_id = auth.uid ()
    )
  );

create policy "turns: insert own"
  on public.interview_turns for insert
  with check (
    exists (
      select 1 from public.interview_sessions s
      where s.id = interview_turns.session_id and s.user_id = auth.uid ()
    )
  );

-- ============ debriefs ============
create table if not exists public.debriefs (
  id uuid primary key default gen_random_uuid (),
  session_id uuid not null unique references public.interview_sessions (id) on delete cascade,
  overall_impression text,
  strengths jsonb not null default '[]'::jsonb,
  priorities jsonb not null default '[]'::jsonb,
  scores jsonb,
  metrics jsonb,
  video_review jsonb,
  transcript_text text,
  created_at timestamptz not null default now ()
);

alter table public.debriefs enable row level security;

create policy "debriefs: select own"
  on public.debriefs for select
  using (
    exists (
      select 1 from public.interview_sessions s
      where s.id = debriefs.session_id and s.user_id = auth.uid ()
    )
  );

create policy "debriefs: insert own"
  on public.debriefs for insert
  with check (
    exists (
      select 1 from public.interview_sessions s
      where s.id = debriefs.session_id and s.user_id = auth.uid ()
    )
  );

-- ============ resumes ============
-- Table created now for the upcoming resumes manager; unused by the UI yet.
create table if not exists public.resumes (
  id uuid primary key default gen_random_uuid (),
  user_id uuid not null references auth.users (id) on delete cascade,
  filename text,
  extracted_text text,
  target_role text,
  updated_at timestamptz not null default now ()
);

create index resumes_user_idx on public.resumes (user_id);

alter table public.resumes enable row level security;

create policy "resumes: select own"
  on public.resumes for select
  using (auth.uid () = user_id);

create policy "resumes: insert own"
  on public.resumes for insert
  with check (auth.uid () = user_id);

create policy "resumes: update own"
  on public.resumes for update
  using (auth.uid () = user_id);

create policy "resumes: delete own"
  on public.resumes for delete
  using (auth.uid () = user_id);
