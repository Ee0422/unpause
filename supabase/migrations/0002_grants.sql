-- Grant least-privilege table access to Supabase's `authenticated` role.
-- RLS policies from 0001_init.sql enforce per-user row isolation on every table.
--
-- The revoke is required because table-creation defaults leave TRUNCATE,
-- REFERENCES and TRIGGER privileges on both anon and authenticated; TRUNCATE
-- bypasses RLS entirely. Revoking everything first and re-granting only what
-- the app uses leaves anon with zero table access and authenticated with the
-- exact DML the route handlers perform.

revoke all on all tables in schema public from anon, authenticated;

grant usage on schema public to authenticated;

grant select, update on table public.profiles to authenticated;
grant select, insert on table public.oauth_accounts to authenticated;
grant select, insert, delete on table public.interview_sessions to authenticated;
grant select, insert on table public.interview_turns to authenticated;
grant select, insert on table public.debriefs to authenticated;
grant select, insert, update, delete on table public.resumes to authenticated;
