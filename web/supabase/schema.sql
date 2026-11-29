-- ML Engineering Academy — Supabase Schema
-- Run this SQL in your Supabase project's SQL Editor (Dashboard -> SQL Editor -> New Query).
-- Safe to re-run when upgrading from Phase 1 to Phase 2.

-- 1. Profiles table (stores user info + daily learning streak)
create table if not exists public.profiles (
  id uuid primary key references auth.users(id) on delete cascade,
  username text,
  avatar_url text,
  current_streak integer not null default 0,
  longest_streak integer not null default 0,
  last_active_date date,
  updated_at timestamptz not null default now()
);

alter table public.profiles enable row level security;

drop policy if exists "Users can view own profile" on public.profiles;
create policy "Users can view own profile"
  on public.profiles for select
  using (auth.uid() = id);

drop policy if exists "Users can insert own profile" on public.profiles;
create policy "Users can insert own profile"
  on public.profiles for insert
  with check (auth.uid() = id);

drop policy if exists "Users can update own profile" on public.profiles;
create policy "Users can update own profile"
  on public.profiles for update
  using (auth.uid() = id)
  with check (auth.uid() = id);

-- 2. Lesson Progress table (per-lesson completion, checkpoints, bookmarks, labs, quizzes)
create table if not exists public.lesson_progress (
  user_id uuid not null references auth.users(id) on delete cascade,
  lesson_slug text not null,
  status text not null default 'not_started'
    check (status in ('not_started', 'in_progress', 'completed')),
  completed_sections text[] not null default '{}',
  bookmarked boolean not null default false,
  lab_completed boolean not null default false,
  quiz_score integer,
  updated_at timestamptz not null default now(),
  primary key (user_id, lesson_slug)
);

-- Idempotent Phase 2 column upgrades for existing Phase 1 tables
alter table public.lesson_progress
  add column if not exists lab_completed boolean not null default false;
alter table public.lesson_progress
  add column if not exists quiz_score integer;

alter table public.lesson_progress enable row level security;

drop policy if exists "Users can view own lesson progress" on public.lesson_progress;
create policy "Users can view own lesson progress"
  on public.lesson_progress for select
  using (auth.uid() = user_id);

drop policy if exists "Users can insert own lesson progress" on public.lesson_progress;
create policy "Users can insert own lesson progress"
  on public.lesson_progress for insert
  with check (auth.uid() = user_id);

drop policy if exists "Users can update own lesson progress" on public.lesson_progress;
create policy "Users can update own lesson progress"
  on public.lesson_progress for update
  using (auth.uid() = user_id)
  with check (auth.uid() = user_id);

drop policy if exists "Users can delete own lesson progress" on public.lesson_progress;
create policy "Users can delete own lesson progress"
  on public.lesson_progress for delete
  using (auth.uid() = user_id);

-- 3. Auto-create profile row when a new user signs up
create or replace function public.handle_new_user()
returns trigger
language plpgsql
security definer
set search_path = public
as $$
begin
  insert into public.profiles (id, username, avatar_url)
  values (
    new.id,
    coalesce(
      new.raw_user_meta_data ->> 'user_name',
      new.raw_user_meta_data ->> 'preferred_username',
      new.raw_user_meta_data ->> 'name',
      split_part(new.email, '@', 1)
    ),
    new.raw_user_meta_data ->> 'avatar_url'
  )
  on conflict (id) do nothing;
  return new;
end;
$$;

drop trigger if exists on_auth_user_created on auth.users;
create trigger on_auth_user_created
  after insert on auth.users
  for each row execute procedure public.handle_new_user();

-- 4. Website Ratings & Reviews (publicly readable, insertable by anon/authenticated)
create table if not exists public.site_reviews (
  id uuid primary key default gen_random_uuid(),
  user_id uuid references auth.users(id) on delete set null,
  author_name text not null default 'Anonymous',
  rating integer not null check (rating between 1 and 5),
  comment text not null default '',
  created_at timestamptz not null default now()
);

alter table public.site_reviews enable row level security;

drop policy if exists "Anyone can view site reviews" on public.site_reviews;
create policy "Anyone can view site reviews"
  on public.site_reviews for select
  to anon, authenticated
  using (true);

drop policy if exists "Anyone can submit a site review" on public.site_reviews;
create policy "Anyone can submit a site review"
  on public.site_reviews for insert
  to anon, authenticated
  with check (
    rating between 1 and 5
    and length(author_name) <= 80
    and length(comment) <= 1000
  );

-- 5. Topic / Course Requests + Community Upvote RPC
create table if not exists public.topic_requests (
  id uuid primary key default gen_random_uuid(),
  user_id uuid references auth.users(id) on delete set null,
  author_name text not null default 'Anonymous',
  title text not null,
  category text not null default 'Programming',
  level text not null default 'Beginner',
  details text not null default '',
  upvotes integer not null default 1,
  status text not null default 'open' check (status in ('open', 'planned', 'completed')),
  created_at timestamptz not null default now()
);

alter table public.topic_requests enable row level security;

drop policy if exists "Anyone can view topic requests" on public.topic_requests;
create policy "Anyone can view topic requests"
  on public.topic_requests for select
  to anon, authenticated
  using (true);

drop policy if exists "Anyone can submit a topic request" on public.topic_requests;
create policy "Anyone can submit a topic request"
  on public.topic_requests for insert
  to anon, authenticated
  with check (
    length(trim(title)) >= 3
    and length(title) <= 120
    and length(details) <= 1000
  );

create or replace function public.increment_topic_upvote(request_id uuid)
returns integer
language plpgsql
security definer
set search_path = public
as $$
declare
  new_count integer;
begin
  update public.topic_requests
  set upvotes = upvotes + 1
  where id = request_id
  returning upvotes into new_count;

  return coalesce(new_count, 0);
end;
$$;

grant execute on function public.increment_topic_upvote(uuid) to anon, authenticated;
