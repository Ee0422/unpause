-- Grant least-privilege table access to Supabase's `authenticated` role.
-- RLS policies from 0001_init.sql enforce per-user row isolation on every table.

grant usage on schema public to authenticated;

grant select, update on table public.profiles to authenticated;
grant select, insert on table public.oauth_accounts to authenticated;
grant select, insert, delete on table public.interview_sessions to authenticated;
grant select, insert on table public.interview_turns to authenticated;
grant select, insert on table public.debriefs to authenticated;
grant select, insert, update, delete on table public.resumes to authenticated;
