create table if not exists public.predictions (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id) on delete cascade,
  image_path text not null,
  model_version text not null default 'unconfigured',
  predicted_label text not null,
  confidence double precision,
  probabilities jsonb,
  created_at timestamptz not null default now()
);

alter table public.predictions enable row level security;
create policy "users can read their own predictions" on public.predictions
  for select using (auth.uid() = user_id);
create policy "users can insert their own predictions" on public.predictions
  for insert with check (auth.uid() = user_id);

-- Create a private Storage bucket named patient-images in the Supabase dashboard.
-- Storage policies should restrict object names to auth.uid()/*.
