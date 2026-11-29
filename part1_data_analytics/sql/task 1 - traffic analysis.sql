/* 	1.1: check completeness
*/
select count(*), min(date_time), max(date_time)
from Metro_Interstate_Traffic_Volume v
;

 
/*	1.2: Annual Traffic Trends
[assumptions]
- data clean up is needed in order to arrive at an accurate and complete analysis
- duplicated hourly lines consolidated with: 
	- highest traffic volume taken (conservative)
	- average temp
- view (hourly) created for "cleaned" data
*/

create view hourly as 
select substr(date_time,1,10) date_only, max(traffic_volume) traffic_volume, avg(temp) temp, max(holiday) holiday,count(*) hrs
from Metro_Interstate_Traffic_Volume 
group by date_time;


with vol_by_year as (
select 
	substr(date_only,1,4) year,
	count(distinct substr(date_only,1,7)) as months_count,
	count(date_only) records_count,
	sum(traffic_volume) traffic_volume_sum,
	avg(traffic_volume) as traffic_volume_avg
from hourly v
where year between '2012' and '2017'
group by year
),

movement_by_year as (
select 
	v.*,
	traffic_volume_sum - lag(traffic_volume_sum) over (order by year) as traffic_change,
	round(100*(traffic_volume_sum - lag(traffic_volume_sum) over (order by year)) / ( lag(traffic_volume_sum) over (order by year) ),1) as traffic_change_pct,
	round(100*(traffic_volume_avg - lag(traffic_volume_avg) over (order by year)) / ( lag(traffic_volume_avg) over (order by year) ),1) as traffic_avg_change_pct
from vol_by_year v
)

select 	
	m.year,m.months_count,m.records_count,m.traffic_volume_sum,
case 	when traffic_change is NULL then ""
		when traffic_change >0 then "increase"
		when traffic_change <0 then "decrease"
		else "no change"
END traffic_volume_change_direction,
	m.traffic_change_pct,round(m.traffic_volume_avg,1) traffic_volume_avg,round(m.traffic_avg_change_pct,2) traffic_avg_change_pct
from movement_by_year m
;
/*
[observations]
- traffic volume increase in the years 2013, 2016 and 2017. however, 2012 only had 3 months worth of data and 2015 only had 7 months so the increase might be because of missing data.
- similiarly, traffic volume in 2014 and 2015 has decreased as well. both years also had missing data. 
- average hourly traffic volume is stable between 3193 and 3376 across the years, within about 5.7% range. 2016 is the lowest and 2017 is the highest.
*/

/*	1.3: Temperature around holidays
[assumptions]
- holiday dates are accurate in the data
- compared average temp and traffic (where available) to arrive at temp and traffic/hr
*/
with holiday_date as (
select 
	distinct date_time,holiday,
	substr(date_time,1,10) date_only,
	substr(date_time,1,4) year, substr(date_time,6,2) month,substr(date_time,9,2) day
from Metro_Interstate_Traffic_Volume v
where 	
	holiday in ('Labor Day','New Years Day')
	and year between '2015' and '2017'
),
	
unique_rows as (
select substr(date_time,1,10) date_only, max(traffic_volume) traffic_volume, avg(temp) temp, max(holiday) holiday,count(*) hrs
from Metro_Interstate_Traffic_Volume 
group by date_time
),

holiday_table as (
select h.holiday,h.date_only,count(hrs) hrs,
       round(avg(temp),1) avg_temp, round(avg(traffic_volume),1) avg_traffic
from unique_rows r
	inner join holiday_date h on r.date_only=h.date_only
group by h.date_only
order by h.holiday,h.date_only
),

yearly_avg as (
select substr(date_only,1,4) year,round(avg(traffic_volume),1) avg_traffic_yrly
from unique_rows
group by year
)

select h.*,y.avg_traffic_yrly
	from holiday_table h
	left join yearly_avg y on substr(h.date_only,1,4)=y.year
;

/*
[observations]
notable year-on-year changes:
1. labor day: average temperature for 2015 and 2016 remains very similiar. 2017 was the coolest of the 3 years.
2. new years day: average temperature for 2016 was lower than 2017 but could be due to missing hours (only has 18 hours compared to 24 in 2017).

relevance to traffic conditions is weak. 
- labor day 2017 was cooler than 2015 yet average traffic remains about the same.
- labor day 2016 had almost the same temperature as 2015 but 11% lower traffic volume.
- new years day 2017 was warmer and busier than 2016 but again could be because of missing hours.
- the holiday effect on traffic looks more relevant than the temperature effect. traffic volume on holidays are much lower than the average yearly traffic volume.

*/